# Forge Hub

Forge Hub builds standalone projects that connect Rust, [C and C++](cli.md#forge-cc-and-forge-c),
[Zig](zig.md), [Go](#go-packages-and-cgo), [Swift](swift.md),
[Objective-C and Objective-C++](objc.md) and [Blood](#blood-packages) through typed interfaces.
[JavaScript, TypeScript and PHP clients](#javascript-typescript-and-php-clients)
can call these modules on macOS and GNU/Linux. Objective-C++ uses the
Objective-C surface with the C++ driver.

Run `forge hub build --plan` to inspect a graph or `forge hub --help`
to list the [project commands](cli.md#forge-hub). A `forge.toml` with a
`[hub]` table in the current directory also enables the short forms
`forge build`, `forge check`, `forge run`, `forge test` and `forge clean`.
Forge never searches parent directories. Pass `--forge-manifest PATH`
to select a Hub project elsewhere. With both manifests present, use
`forge build --manifest-path Cargo.toml` to select Cargo. Combining
selectors is an error.

## Try a C executable with a Zig library

Create `forge.toml` with these tables.

```toml
[hub]
schema = 1
package = "demo"
major = 1
default = "player"

[profile.dev]
lto = "off"

[profile.release]
lto = "auto"

[modules.dsp]
lang = "zig"
root = "gain.zig"
exports = ["fn gain(x: u32) -> u32"]

[modules.app]
lang = "c"
sources = ["app.c"]
deps = ["dsp"]

[targets.player]
kind = "bin"
entry = "app"

[targets.signal]
kind = "staticlib"
public = ["dsp"]
```

In `gain.zig`, write an ordinary Zig function.

```zig
pub fn gain(x: u32) u32 {
    return x *% 3;
}
```

In `app.c`, include the generated header.

```c
#include "forge/dsp.h"
#include <stdio.h>

int main(void) {
    printf("%u\n", dsp_gain(7));
    return 0;
}
```

Run `forge hub run --explain-misses` to print 21. Change the factor to 4 and
run it again. The C object and guard stay cached and the new image prints 28.
This graph needs a C compiler and Zig 0.16 or 0.17. CI uses Zig 0.17.1. With the default allocator, only graphs with Rust
modules require rustc. Select compilers with `CC`, `CXX`, `FORGE_ZIG_BIN`,
`FORGE_SWIFT_BIN`, `FORGE_BLOOD_BIN` or `RUSTC`.

- `forge build --plan` resolves the selected graph and prints its contract hashes.
- `forge check --all-targets` compiles the modules and checks their exports without publishing an image. Go and script entries also exercise the final link in a temporary directory.
- `forge build --release --target signal` publishes an archive, C headers, canonical interfaces and `link.json`. Use the recorded roots and libraries when linking an archive.
- `forge run -- ARG` and `forge test -- ARG` execute the selected binary and propagate its exit status. Use `test --all-targets` to run each binary as its own process.
- `forge clean` removes local products under `target/forge/<triple>/<profile>/<target>`. The shared Store survives. Add `--no-store` to a subsequent build to bypass it.

Hub builds independent modules concurrently. Use `-j 2` or `--jobs=2` to
override `FORGE_JOBS`. The default is half the available CPUs rounded up,
capped at four. `-j1` runs one job at a time. Diagnostics and link inputs
follow the plan order. Go packages share one runtime. The Go archive shares
the available CPUs with jobs running or admitted alongside it. When it runs
alone, it can use every CPU.

Zig modules share one compiler-rt object. When a launcher delegates to another
executable, Hub keeps the launcher for all compilations and skips object
reuse because `zig env` can omit flags and environment changes. With a direct
compiler, release builds with LTO share one `zig env` and `--show-builtin`
pair per distinct command across roots. Only invocations with an explicit
architecture and OS and `-mcpu=baseline` can reuse a pair from
`$FORGE_HOME/cache/zig-queries`. The key covers compiler identity, working
directory, flags and the Zig and SDK environment. Each root and its imports
still have their own object key.

## Contracts

Replace `exports` with `iface = "api/dsp.forge"` to read the same grammar from a file.
For example, the following declarations define a different surface.

```text
record Pair { left: u32, right: u32 }
enum Fault { empty = 1, invalid = 9 }
variant Item { none = 0, number(u32) = 1, pair(Pair) = 2 }
fn flip(x: Pair) -> Pair
fn first(samples: Slice<u32>) -> Option<u32>
fn read(text: StrView, bytes: BytesView) -> Result<u32, Fault>
```

Use `forge iface diff OLD NEW` to compare two source contracts or two canonical
`.forge-iface.json` files. A breaking change exits with status 1. Adding a function
is source compatible. Any changed module ABI requires direct clients to rebuild.
The `fh1` symbols carry a full BLAKE3 hash of the resolved types, physical
signatures, target and boundary rules. Each client object retains a reference to every imported
contract even when the last call disappears. A stale client therefore fails
to link against a changed provider.

| Language | Client | Provider |
| --- | --- | --- |
| C | Include `forge/dsp.h`, call `dsp_flip`, `dsp_try_first` and `dsp_read` | Define `flip`, `try_first` and `read`. Generated types include `dsp_Pair` and constants such as `dsp_Fault_empty`. A single source can use static functions. For several sources provide a common `header`. |
| Go | Import `"forge.local/hub/dsp"` and call `dsp.Flip` | Define exported Go functions. Use generated records, read-only views and error constants. |
| Rust | Use `crate::dsp` and call `dsp::flip` | Set `root` to a Rust file with public functions. Import `crate::exports::{Pair, Fault}`. Use slices, `&str`, `Option` and `Result`. |
| Zig | Use `const dsp = @import("forge/dsp.zig");` and call `dsp.flip` | Set `root` to a Zig file with public functions. Use `@import("root").Pair`, `[]const u8`, `?u32` and `@import("root").FaultError!u32`. |
| C++ | Include `forge/dsp.hpp`, call `dsp::flip` | Define ordinary free functions. Use `dsp::Pair`, `std::span<const T>`, `std::string_view`, `std::optional` and `std::expected`. |
| Swift | Call `dspFlip(_:)` with a `DspPair` | Define `func flip(_ x: DspPair) -> DspPair`. Use `UnsafeBufferPointer`, optionals and typed `throws(DspFault)`. |
| Objective-C and Objective-C++ | Import `ForgeDsp.h`, call `FHDspFlip` | Define free functions. A fallible function returns `BOOL` with a success output and an optional `NSError **`. Use `FHDspErrorDomain` and the declared error code. |
| JavaScript and TypeScript | Import `./forge/dsp.mjs` and call `dsp.flip({left: 1, right: 2})` with a namespace import. | Client only |
| PHP | Call `\Forge\dsp\flip(new \Forge\dsp\Pair(1, 2))` using PHP FFI. | Client only |
| Blood | Call `hub.dsp.flip`, `hub.dsp.first` and `hub.dsp.read` with `needs { hub.dsp.Service }`. | Set `root` to `path/package.blood`. Define `pub fn flip`, `first` and `read`. Use `hub.exports.Pair`, `hub.exports.Fault`, `[u32]`, `str`, `[u8]`, `Option` and `Result`. |

Set `lang` to `cpp` for `.cpp`, `.cc` or `.cxx`, `swift` for `.swift`,
`objc` for `.m` and `objcpp` for `.mm`. List the files under `sources`.
Multi-file Clang providers declare a common `header`. The C++ driver
uses C++23 and needs a standard library with `std::expected`. Swift 6
and Objective-C require macOS. Forge generates the Swift bridging header
and C entry points. Use `main.swift` for top-level executable statements.
Objective-C builds enable ARC and link Foundation. Use
`frameworks = ["CoreAudio"]` to request additional frameworks.

Records have native C layout. Closed enums have explicit unsigned 32-bit values.
Error codes are in 1 through 2147483647. Results can contain `unit`, a POD, an owned buffer or an owned
resource. Each value except `unit` can also be optional. In C, optional returns use a boolean and an output pointer.
Fallible returns use a status and a success output pointer, omitted for `unit`.
For a fallible optional return, add a `uint8_t *present` before the output.
Zero signals success. Never read an absent output or one returned on error.

A variant has an explicit 32-bit tag followed by a naturally aligned union.
When all cases are empty it contains only the tag. Tags are unique decimal
values. Only the active payload may be read. For the example above, a Rust
client constructs `dsp::Item::number(7)`, Swift uses `DspItem.number(7)`,
Zig uses `dsp.Item.number(7)`, Blood uses `hub.dsp.Item.number(7)` (with
`is_none()` / `as_number()`) and C++ uses `dsp::Item_number(7)`.
C and Objective-C use `dsp_Item_number` for the tag and `payload.number`
for the value. Unknown tags terminate before typed access.

A view borrows one readable, immutable allocation until the call returns.
C receives a const pointer and a count in elements. Empty views travel as
`(NULL, 0)`. `StrView` requires UTF-8 and permits embedded zero bytes.
Range checks cannot establish whether a pointer still refers to live memory.
Invalid data and unexpected panics terminate the process. C code must never
jump out through a foreign stack frame.

## JavaScript, TypeScript and PHP clients

On macOS and GNU/Linux, a `bin` target can start in JavaScript (`js`),
TypeScript (`ts`) or PHP (`php`). The entry calls its direct dependencies
through generated bindings. Those providers can use any native Hub language
available on the host. The target already publishes the native library
with its bindings, so there is no separate addon target.

For example, save this manifest as `forge.toml`.

```toml
[hub]
schema = 1
package = "demo"
major = 1
default = "web"

[modules.dsp]
lang = "c"
sources = ["dsp.c"]
exports = ["fn gain(x:u32)->u32"]

[modules.client]
lang = "js"
root = "index.mjs"
deps = ["dsp"]

[targets.web]
kind = "bin"
entry = "client"
```

In `dsp.c`, implement the contract.

```c
static uint32_t gain(uint32_t x) { return x * 3; }
```

In `index.mjs`, import the generated module by its relative path.

```js
import { gain } from './forge/dsp.mjs';
console.log(gain(Number(process.argv[2])));
```

Run `forge run -- 7` to print 21. For TypeScript, change the client to
`lang = "ts"` and `root = "index.ts"`. Keep the `.mjs` import.

```ts
import { gain } from './forge/dsp.mjs';
const result: number = gain(Number(process.argv[2]));
console.log(result);
```

For PHP, use `lang = "php"` and `root = "index.php"`. The runner loads
the generated autoloader before the entry.

```php
<?php
declare(strict_types=1);
echo \Forge\dsp\gain((int)$argv[1]), "\n";
```

### Artifacts and commands

Hub stages the single entry file as `<target>.<extension>` under
`target/forge/<triple>/<profile>/<target>/bin/`. The directory also
contains `link.json` and the following files. Keep them together when
moving the program. Only the entry is copied from the application source
tree. Other relative imports resolve from the published directory.

| Client | Entry extensions | Native image and generated files |
| --- | --- | --- |
| JavaScript | `.mjs`, `.js` (ES modules), `.cjs` (CommonJS) | `<target>.node`, `package.json`, `forge/<dep>.mjs`, `forge/<dep>.d.ts`, `forge/<dep>.d.mts` |
| TypeScript | `.ts`, `.mts` | Same as JavaScript. The `.d.mts` declarations resolve explicit `.mjs` imports under `NodeNext`. |
| PHP | `.php` | `lib<target>.so` on Linux or `lib<target>.dylib` on macOS, `forge/autoload.php` and `forge/<dep>.php` |

The JS facade uses `createRequire(import.meta.url)` to load a Node-API v8
addon. A `.cjs` entry can use `import('./forge/dsp.mjs').then(({gain}) => console.log(gain(7)))`.
The addon needs a C compiler and the native providers' toolchains. It uses
embedded declarations and needs no Node headers, package installation or
`node_modules`. Only the two Node-API registration symbols are public.
PHP uses `FFI::cdef` with the public `fh1` signatures and a path relative
to the generated module. The library exports the entry's direct contracts
and their validators. PHP needs no development headers or version-specific
extension.

- `forge build --plan` validates the selected graph without a runtime or compiler.
  In Phase 1 these three languages are clients only. Use `lang`, `root` and
  optional `deps`. A script cannot export a contract, be a dependency, or
  appear in a library's `public` list. The plan also checks binding names,
  including case-insensitive collisions in PHP.
- `forge build` links and verifies the native image without starting the
  runtime. Native objects and the generated C companion use the Hub cache.
  `--explain-misses` shows cache decisions. `--no-store` bypasses the shared
  Store. Changing the entry updates the published program and the link key.
- `forge check` links in a temporary directory, verifies the exports and
  checks syntax with the selected runtime when available. It neither evaluates
  the entry nor publishes a product. TypeScript gets a syntax check only.
- `forge run -- ARG` and `forge test -- ARG` forward arguments and preserve
  the exit status. `forge clean` removes the generated directory with the
  other local products.

For JS and TS, set `FORGE_JS_BIN` to an executable path or name. It takes
precedence over `FORGE_NODE_BIN`. Otherwise Hub tries `node` and then `bun`.
Use `FORGE_JS_BIN=bun forge run -- 7` to select Bun. JavaScript runs on
Node.js 18+ or Bun. TypeScript uses Bun's native support or Node.js 22.6+
with erasable syntax. Hub adds `--experimental-strip-types` only on Node
22.6 through 22.17 and 23.0 through 23.5. If the default Node is too old
for TypeScript, Hub tries Bun. Runtime overrides select a single executable,
without shell parsing.

PHP uses `FORGE_PHP_BIN` or `php`. Use 64-bit PHP 8.1+ with the FFI
extension. Hub sets `-d ffi.enable=true` and `auto_prepend_file` for the
child process. To invoke the example outside Hub, run
`php -d ffi.enable=true -d auto_prepend_file=forge/autoload.php web.php 7`
from its `bin` directory. Use `declare(strict_types=1)` at PHP call sites
to prevent implicit scalar coercions.

### Script contract types

| Hub | JavaScript and TypeScript | PHP |
| --- | --- | --- |
| `bool`, 8 to 32-bit integers, `f32`, `f64` | `boolean` or `number` | `bool`, `int` or `float` |
| `i64`, `isize` | `bigint` | `int` |
| `u64`, `usize` | `bigint` | `int` or an unsigned decimal string. Values above `PHP_INT_MAX` return as strings. |
| `unit` | `undefined` | `void` |
| `StrView`, `BytesView` | `string`, `Uint8Array` | UTF-8 string, binary string |
| `Slice<T>` | Matching typed array, e.g. `Int16Array` or `BigUint64Array`. Use `Uint8Array` of 0 or 1 for booleans, `Uint32Array` for enums, and arrays of objects for records and variants. | A list of values of type `T` |
| `record Pair` | `{left: 1, right: 2}` | `new \Forge\dsp\Pair(1, 2)` with readonly fields |
| `enum Fault` | Numeric constants such as `Fault.empty` | Backed enum cases such as `\Forge\dsp\Fault::empty` |
| `variant Item` | `{tag: Item.number, payload: 7}` or `{tag: Item.none}` | `\Forge\dsp\Item::number(7)` or `\Forge\dsp\Item::none()` |
| `Option<T>` return | `T` or `null` | `T` or `null` |
| `Result<T, Fault>` return | Returns `T` or throws `FaultError` with a numeric `code` | Returns `T` or throws `\Forge\dsp\FaultError` with an `error` enum case |

Input checks cover scalar ranges, finite floating-point values, enum and
variant tags, and UTF-8. Views are copied for the synchronous call and
empty views cross as `(NULL, 0)`. JavaScript rejects lone surrogates
and requires ordinary, attached array buffers. Only a successful, present
output is read, including for `Result<Option<T>, E>`. A type imported
from another provider, such as `base.Point`, appears as `base_Point`
in the TypeScript declarations and as `\Forge\base\Point` in PHP.

Direct interfaces with `OwnedBytes`, `OwnedString`, `OwnedVec`, `Own`,
`Borrow` or resources fail at `--plan` in Phase 1. Native modules behind
those interfaces can still use ownership privately. The usual `--allocator`
policies and [Hub LTO rules](#linking-and-optimization) apply to the native
graph. The runtime bridge stays native. Go providers share one embedded
runtime, so load only one such image per process. On Linux, an image
containing Go stays loaded until process exit.

## Blood packages

Use [`forge blood`](blood.md) with Blood v0.0.28 (Forge also supports v0.0.26,
v0.0.25 and v0.0.19) to build Blood packages either as standalone executables or
as first-class mixed-language Forge Hub modules (libraries and executables) on
macOS arm64 (`minimum_os >= 15.0` if set) and Linux x86-64/arm64.

### Mix a Blood library with a Rust executable

Set `lang = "blood"` and `root = "path/package.blood"` (no `sources`, `header`,
or `frameworks`). Blood library modules declare `exports` or `iface` and can be
consumed by Rust, C, C++, Zig, Go, Swift, Objective-C, Objective-C++, or other
Blood modules across `bin`, `staticlib`, `cdylib` (`sharedlib`), and `c-shared`
targets.

```toml
[hub]
schema = 1
package = "demo"
major = 1
default = "player"

[profile.dev]
lto = "off"

[profile.release]
lto = "auto"

[modules.dsp]
lang = "blood"
root = "dsp/package.blood"
# Optional: custom runtime prefix (default: deterministic fh1_b_<mod>_<hash>)
# rt_prefix = "dsp_rt"
# Optional: Blood namespace exporting the contract functions (default: package name)
# namespace = "dsp"
exports = [
  "record Pair { left: u32, right: u32 }",
  "enum Fault { empty = 1 }",
  "fn flip(x: Pair) -> Pair",
  "fn sum(samples: Slice<u32>) -> Result<u32, Fault>",
]

[modules.app]
lang = "rust"
root = "app/main.rs"
deps = ["dsp"]

[targets.player]
kind = "bin"
entry = "app"
```

In `dsp/package.blood`, declare an ordinary Blood package:

```blood
Package {
    name: "dsp"
}
```

In `dsp/lib.blood`, implement the exported functions using the generated
`hub.exports` package for the module's own exported nominal types (and
`hub.<dep>` packages with `needs { hub.<dep>.Service }` when calling Hub
dependencies that declare functions):

```blood
namespace dsp

pub fn flip(x: hub.exports.Pair) -> hub.exports.Pair {
    hub.exports.Pair { left: x.right, right: x.left }
}

pub fn sum(samples: [u32]) -> Result<u32, hub.exports.Fault> {
    if samples.len() == 0 {
        return .Err(hub.exports.Fault.empty())
    }
    let total = 0u32
    for v in samples {
        total += v
    }
    .Ok(total)
}
```

In `app/main.rs`, call `crate::dsp` like any other Hub dependency:

```rust
use crate::dsp::{self, Pair};

fn main() {
    let p = dsp::flip(Pair { left: 2, right: 5 });
    let s = dsp::sum(&[p.left, p.right]).unwrap();
    println!("{s}");
}
```

### Mixed Blood executables vs standalone fast-path

- **Standalone Blood `bin` fast-path**: A Blood `bin` entry with `deps = []`
  and no `exports`, `iface`, `rt_prefix`, `namespace`, or `minimum_os` stays on
  the standalone `forge blood` executable path (`Blood native link` in
  `forge build --plan`). Blood owns the runtime and link, so `std.os.args()`
  works normally while Hub bindings, framework settings, `minimum_os`, Forge
  allocators and required Hub LTO are unavailable.
- **Mixed Blood `bin` (`entry` with `deps`)**: A Blood `bin` entry with one or
  more Hub `deps` compiles as a mixed Hub module (`native link` in `--plan`; put
  Blood exports in a separate library module rather than on a `bin` entry).
  Write `pub fn main()` or `pub fn main() -> u8` (with
  `needs { std.sys.Stdio, hub.<dep>.Service, ... }` and no `fails { ... }`) in
  the target namespace. Hub stages a private Blood workspace, rewrites the entry
  function for Blood's `@export` bridge, and links it through a native C entry
  launcher. `std.os.args()` is only populated in standalone Blood `bin`
  (`deps = []`).

### Blood Hub rules, runtime isolation and LTO

- **Manifest keys**: `rt_prefix` and `namespace` are optional Blood-only module
  keys (rejected on other languages and on standalone Blood `bin`). `rt_prefix`
  must match `[A-Za-z][A-Za-z0-9_]*`, be at most 32 characters, have no
  trailing `_`, and not be `"blood"`. `namespace` defaults to `package.blood`'s
  `name` (or the prefix of `entry` for a mixed Blood `bin`).
- **Package inputs**. Hub stages transitive `.Path` dependencies and local
  workspace members referenced by name. It rewrites paths only in the staged
  copies. The generated workspace uses the original root's `package.lock` and
  `grants`. For a standalone package, declare grants in `package.blood` and
  put `package.lock` beside it. For a workspace member, keep the lock at the
  workspace root and declare grants in `workspace.blood` or the root
  `package.blood`. The bridge requests the capabilities declared by the
  package and its direct production dependencies. Hub reports symbolic links
  and unresolved local dependencies during `--plan`.
- **Native inputs**. Keep `c_sources` and `include_dirs` inside the package.
  Their paths are relative to `package.blood`, even with a separate `src`
  directory. Hub skips build and cache directories and nested packages.
  Blood v0.0.28 cannot embed `lib_dirs`, `libs`, `frameworks` or `ld_flags`
  in a static archive. Hub rejects these options for the host at plan time.
- **Generated bindings**: Hub stages a private workspace per Blood module with
  generated `hub.exports` and `hub.<dep>` packages. Enums emit as
  `@repr(transparent)` `u32` wrapper structs with case constructors and
  `from_u32(v)`; variants emit as `@repr(C)` tag-plus-payload structs with case
  constructors and `is_<case>`/`as_<case>` accessors.
- **Effects of exported functions**. The generated `hub_bridge` provides
  `hub.<dep>.Service` for direct Hub dependencies with functions and
  `std.Unsafe` when the adapter must write through an output pointer. Library
  exports cannot rely on `std.sys.Host` or its effects such as `std.sys.Stdio`.
  Keep those operations in the caller or expose them through a Hub dependency.
  The launcher for a mixed Blood `main` provides `std.sys.Host` separately.
- **Multiple Blood modules**: Several Blood modules can link into the same
  `bin`, `staticlib`, `cdylib`, or `c-shared` target without runtime symbol
  collisions. When `rt_prefix` is omitted, Hub derives a deterministic unique
  `--rt-prefix` scoped to `(hub.package, hub.major, module)` and checks prefix
  uniqueness across the target plan. On Linux, Hub automatically links
  `-lpthread -ldl -lm` when mixed Blood modules are present.
- **Trap-to-abort guarantee**: Each mixed Blood module is wrapped by a generated
  C relay (and C entry launcher for mixed Blood `bin`) that validates ABI values
  and checks `<rt_prefix>_last_trap_code() != 0`, calling `abort()` on any Blood
  runtime trap so traps never unwind or leak across the FFI boundary. Hub also
  verifies that every expected `fh1_blood_*` symbol and
  `<rt_prefix>_last_trap_code` is defined in each `.blood.a` archive.
- **Phase 1 contract types**: Mixed Blood modules support all scalar types
  (`bool`, integers, `usize`/`isize`, `f32`, `f64`, `unit`), read-only views
  (`Slice<T>`, `BytesView`, `StrView`), records, enums, variants, `Option<T>`
  and `Result<T, E>`. Ownership and resource transfer contracts (`OwnedBytes`,
  `OwnedString`, `OwnedVec`, `Own`, `Borrow`) are not yet supported for Blood
  and are rejected at `plan` time. Hub reserves `Service` for generated Blood
  services. Blood reserves the type names `String` and `Substring` and the
  constructor names `copy` and `clone`.
- **LTO and caching**: Blood modules compile through
  [`forge blood --emit staticlib`](blood.md#static-libraries---emit-staticlib),
  so Blood's own shards are compiled and cached with Forge's backend. At the
  Hub link step, `lto = "auto"` keeps each `.blood.a` archive native
  (`ir: false`) while still fusing other eligible modules in the image.
  Hub rejects `lto = "required"` for mixed Blood release links even during
  `--plan`. For packages with dependencies or native inputs, Hub passes the
  staged files to Blood on each build so it can recheck those inputs.
  `--explain-misses` includes Blood build receipts, and `--no-store` uses a
  temporary store.

## Go packages and cgo

Use a local Go 1.24 or newer toolchain with cgo and a host C compiler on
macOS or GNU/Linux, arm64 or amd64. To run the Zig example from Go, keep
the Zig module and target and replace the app table with the following.

```toml
[modules.app]
lang = "go"
go_mod = "app/go.mod"
package = "."
deps = ["dsp"]
```

Create a Go module under `app` and put this in `app/main.go`.

```go
package main

import (
    "fmt"
    "forge.local/hub/dsp"
)

func main() {
    fmt.Println(dsp.Gain(7))
}
```

Hub uses the [Forge compiler overlay](go.md) for Go packages by default.
The [optional compiler package](go-toolchains.md) uses Go 1.27.5.
`--go-mode=cache` selects Go's compiler with the store. The flag overrides
`FORGE_GO`, which takes precedence over `FORGE_GO_MODE`. Both modes retain the Go scheduler, GC and
cgo transitions. Prefer slices for batch operations that amortize call cost.

A provider uses the same `go_mod` and `package` keys with `iface` or
`exports`. Select a package relative to the module root, for example
`package = "./metrics"`. Put exports in an importable package. For the
contract in the table above, implement the following functions there.

```go
package metrics

import d "forge.local/hub/dsp"

func Flip(x d.Pair) d.Pair { return d.Pair{Left: x.Right, Right: x.Left} }

func First(samples d.View[uint32]) (uint32, bool) {
    if samples.Len() == 0 {
        return 0, false
    }
    return samples.At(0), true
}

func Read(text, data d.View[byte]) (uint32, error) {
    if text.Len() == 0 {
        return 0, d.FaultEmpty
    }
    return uint32(data.Len()), nil
}
```

* Go clients pass strings and slices for synchronous views. Keep the
  backing storage immutable for the call. Go providers get read-only
  `View[T]` values with `Len`, `At` and `Copy`. Only a copy may escape the
  call. The generated adapter passes pointer and count separately, handles
  empty inputs and keeps Go storage alive through cgo.
* Use `d.ItemNumber(7)` and `n, ok := item.Number()` for variants.
  A fallible optional returns `(T, bool, error)`. Return the declared
  error enum directly. It exposes `Domain()` and `Code()`. An unexpected
  panic in an exported call or destructor prints the panic value and Go
  stack to standard error before aborting. Do not call `runtime.Goexit`
  or invoke Go from a signal handler.
* `d.NewOwnedBytes(src, capacity)`, `d.NewOwnedString(s, capacity)` and
  `d.NewOwnedSampleVec(samples, capacity)` copy into native storage under
  the selected allocator. Capacities count bytes for strings and bytes,
  elements for vectors. Use `Copy()` or `String()` to keep Go data. The
  descriptor carries a native release callback. All bindings share
  `OwnedBytes`, `OwnedString` and `OwnedVec[T]`. A generated name such as
  `d.OwnedSampleVec` aliases `d.OwnedVec[d.Sample]`.
* A Go provider constructs a resource it declares with
  `d.NewMeter(value, func(v any) { ... })`. A `d.BorrowMeter` exposes
  `Value()` for the call. The native registry owns a numeric
  `runtime/cgo.Handle` token until the last borrow ends. Owners share
  synchronized state across Go copies. Use `defer owner.Close()`.
  Passing an owner to an `Own` parameter moves it, invalidating all aliases.
  The bindings check every borrow and move before consuming any inputs.
  Go exports release consumed arguments on return unless moved onward.
* Imported types alias the producer's bindings. For example, a middle
  module can call `d.ReadMeter(m)` with a `d.Meter` or a forwarded
  `mid.BorrowDspMeter`. A native resource stays opaque. Only the declaring
  Go provider gets a constructor for its resource.

Go callers can use the generated contract for a Go provider, including
the usual slice, borrow and move conversions. To call the implementation
package directly, pass `d.NewView(samples)` for a slice and use
`d.WithMeter(m, func(b d.BorrowMeter) { ... })` for a scoped borrow.
Keep the borrow on the calling goroutine for the duration of the callback.

Forge generates a private `go.work` and the `forge.local/hub` bindings under
the target directory. A native entry links one Go `c-archive` and C relays
checked against its header. A Go entry includes any callbacks via a build
overlay. The external linker receives ordered BLAKE3-named native archives
in `-ldflags`.
Go executables and `c-shared` libraries load every member of synthesized
object groups with `-force_load` on macOS and `--whole-archive` on Linux.
This preserves constructors and Objective-C categories. Ordinary static
libraries keep their usual symbol-based extraction. Hub removes obsolete
archive copies from the target's object directory on subsequent links.
Hub Go builds use `-trimpath`, so changing a provider body changes the
link action without embedding its path in the Go main package. Use
`--explain-misses` to see compile and link counts. The Hub disables
cross-language LTO for these images and rejects required fusion.

A process may contain **one Go runtime**. For a standalone dynamic
deployment select `kind = "c-shared"` with `public` explicitly. Never load
it into a Go executable, alongside another Go library, or unload the
runtime. Hub rejects duplicate module identities, cross targets, conflicting
Go build flags and extra package link inputs such as `.syso`, pkg-config
and custom cgo linker flags. Declare native providers in the Hub graph.

## Transferring data and resources

```text
resource Meter
record Sample { value: u64 }
enum Fault { invalid = 9 }
fn create_meter() -> Own<Meter>
fn push(m: Borrow<Meter>, samples: OwnedVec<Sample>) -> Result<unit, Fault>
fn label(m: Borrow<Meter>) -> OwnedString
fn echo(b: OwnedBytes) -> OwnedBytes
```

A moved parameter becomes the provider's responsibility when the entry point
accepts the call. It stays consumed on a declared error. Prepare fallible
conversions before calling. The caller keeps its inputs if preparation fails.
Pass distinct, writable owner cells. A borrowed view must stay live and
disjoint from transferred storage. Contract violations terminate the process.

All three buffer types use the SDK's `fa_buffer_v1`. Its length and capacity
count bytes, including for vectors. Elements must be nonempty POD values.
Strings use strict UTF-8 with explicit lengths and allow interior zeroes.
Only the producer may resize. An empty result releases any reserved capacity
before returning a canonical empty descriptor. Destruction clears the cell
before calling the producer once with the allocation's full capacity.

A C provider for `echo` can transfer the allocation without copying it.

```c
static OwnedBytes echo(OwnedBytes *b) {
    return fh1_move(b);
}
```

| Language | Create, transfer and release |
| --- | --- |
| C | Check `fh1_alloc(&b, len, capacity, alignment)` before filling the data. Use `fh1_move` and `fh1_destroy` for buffers, `fh1_take` and `fh1_close` for handles. |
| Rust | `OwnedBytes::copy_from(&[42], 8)` returns an option. Pass owners by value. Borrow with `as_slice()`, `as_str()` or a reference to an owner. Drop releases the value. |
| Zig | Check `OwnedBytes.copyFrom(&.{42}, 8)`, pass a pointer to move, use `take()` to return a parameter and `defer b.deinit()` for local cleanup. |
| Go | Use `dsp.NewOwnedBytes(src, capacity)` and `defer b.Close()`. Passing the owner to a consuming binding moves it across all copies. |
| C++ | Use `dsp::OwnedBytes::copy_from(span, capacity)`, `view()` and `std::move`. The move-only owner releases on scope exit. |
| Swift | Use `DspOwnedBytes(copying: [42], capacity: 8)`, `withBuffer` and `close()`. A shared class instance owns one synchronized cell. |
| Objective-C and Objective-C++ | Use `FH1Owner` under ARC. Pair `beginBorrow` with `endBorrow` and keep the owner alive throughout. Call `close` for deterministic cleanup. |

Resource IDs contain a nonzero slot index and generation. A producer can
register context and a destructor with `dsp_Meter_create(context, drop)`.
During a borrow, `dsp_Meter_context(handle)` returns that context. Access
is serialized by default. Producers with thread-safe contexts may opt into
concurrent access with `fh1_create(dsp_Meter_TYPE, context, drop, 1)`.
Closing blocks new loans and defers the destructor until the final loan
ends. Closing the same emptied cell again is harmless. Never duplicate a
raw owner or reuse a moved handle. Keep the producer image loaded until
every call, borrow and destructor has finished.

A provider receiving `m: Borrow<dsp.Meter>` can pass `m` directly to
another function expecting the same borrow. Use `dsp::label(m)` in Rust
and C++, `dsp.Label(m)` in Go, `dspLabel(m)` in Swift or `dsp.label(m)` in
Zig. The original caller retains ownership. Keep the forwarded borrow
within the call that received it.

## Allocator selection

See [Forge Alloc](forge-alloc.md) for the available profiles and runtime requirements.

`--allocator` overrides `FORGE_ALLOCATOR`. All three choices use the same
`fh1` signatures. The link plan records the selected profile and `alloc_id`.

- `system` is the default. Hub constructors use the system allocator.
  A producer with its own allocator can call `fh1_register(&b)` once on a
  fully initialized descriptor. On failure it retains the original block.
- `forge` uses one default domain per linked image. Each Hub allocation
  retains the domain until its sized free, which may run on another thread.
- `forge-hardened` additionally checks live transfer provenance and enables
  the allocator's hardened protections. Address reuse can still hide a stale
  native copy.

Forge profiles use a combined `forge-allocator-abi` archive built with
`staticlib` and, for the hardened profile, `hardened`. Building from source
requires Cargo and rustc. An explicit `FORGE_ALLOC_ARCHIVE` must provide the
matching layout sentinel, private shims and SDK functions. These choices
affect Hub buffers by default. Native collections, libc and ARC retain their
own allocation policies. A matching layout ID across images does not imply a
shared heap.

For a Zig 0.16 or 0.17 module, set `zig_allocator = true` in its
`[modules.<name>]` table and build with `--allocator=forge` or
`--allocator=forge-hardened`. Hub exposes the [Zig SDK](forge-alloc.md#zig)
as `@import("root").forge_alloc` only in that module. A dependency named
`forge_alloc` would conflict with this binding. Pass the allocator explicitly
to the collections that should use it.

```zig
const a = @import("root").forge_alloc.allocator();
var values: @import("std").ArrayList(u32) = .empty;
defer values.deinit(a);
try values.append(a, 42);
```

## Linking and optimization

Use `kind = "cdylib"` (also accepted as `"sharedlib"`) and
`public = ["dsp"]` for a dynamic library on macOS or GNU/Linux.
Only the listed interfaces publish entry points, sentinels and validators.
Each public owned interface exports a contract-specific table of ownership
operations. In a shared library client, use the producing module's table
(e.g. `dsp_fh1.alloc`, `dsp_fh1.destroy(&buffer)`, `dsp_fh1.live()`) and typed
resource helpers such as `dsp_Meter_close(&meter)`. Pair each
`dsp_Meter_borrow(meter)` with `dsp_Meter_end(meter)`. For a resource
re-exported by `mid`, use the publishing module's prefix, as in
`mid_dsp_Meter_close(&meter)`. Handles and buffer
provenance belong to one image, even if two images issue the same handle
number. The runtime functions, allocator SDK and private shims stay local
to the image.
Forge checks the linked exports and writes the public C headers, contracts
and `link.json` next to the library. macOS libraries use an `@rpath` install
name. Supply the library directory as a runtime search path in your client.

Dev builds keep each module separate. Release builds default to
`lto = "auto"`. Set `lto = "off"` or pass `--no-lto` for an optimized
build without shared IR. Use `lto = "required"` to reject a native fallback.
The plan records the ordered inputs, driver arguments, body provenance,
ABI hashes, guards, runtime flags and the link outcome. In `link.json`,
`"lto": "optimized"` means Forge optimized a single IR unit without
merging another unit or importing any bodies.

Release links can fuse C, Zig and Swift callers with stateless C++
providers. Use Clang for C and C++ LTO (on GNU/Linux set
`CC=clang CXX=clang++`). A small `noexcept` integer function is a good
candidate. Hub checks the IR and object together. Live exception handlers,
constructors, weak or grouped definitions, static guards and thread-local
storage keep a provider native. Contract checks always stay native.
A C++ entry that only consumes contracts can still fuse with its dependencies
when it instantiates standard library templates. The linker resolves those
definitions under the usual whole-program rules.

Release builds of standalone multi-file C++ entries reuse a shared
precompiled header on macOS when the common include prefix is eligible.
On a cold build or after an edit, an STL-heavy C++ provider that Hub
rejects compiles twice, once as the Forge candidate and once natively.
Unchanged builds reuse the cached native object and rejection. Changes to
headers, compiler, flags or contract also invalidate that decision.
A cached fallback still fails in `required` mode.

On arm64 GNU/Linux a Zig entry with an exported C ABI can fuse with C++.
Zig 0.16's default startup can pull in a panic handler with incompatible
system call signatures. That input falls back in `auto` and fails in
`required`.

On arm64 macOS, C and Swift callers can also inline scalar Objective-C
and Objective-C++ exports. Hub keeps the provider object in place and
copies the complete autorelease pool and catch path with the computation.
When the other inputs can fuse together, Hub keeps Objective-C and
Objective-C++ providers native and fuses the other inputs, including
eligible Rust archive members. Dynamic dispatch, ARC ownership transfers,
classes and categories stay native. Keep the published `-Wl,-ObjC` flag
when linking a static library so the linker loads categories even without
a direct symbol reference.

On arm64 macOS and arm64 GNU/Linux, a native entry can inline Rust from
the composed static library. The Rust baseline matches rustc's defaults of
`apple-m1` on arm64 macOS and `generic` on arm64 GNU/Linux. In particular,
macOS keeps the same `aes`, `lse` and `dotprod` target features in dev and
release. On x86-64, Rust members of a native-root image stay native in
`auto`, and `lto = "required"` rejects that configuration.

The Hub keeps rustc's original objects in the archive. Both the reference
link and any native fallback use those objects unchanged. Only members
extracted by the reference link can participate in fusion. The link plan
explicitly supplies a companion index with the canonical archive path and
BLAKE3 digest, member names, positions and digests, IR and code generation
options. An adjacent file cannot opt an ordinary archive into fusion.

Forge checks the target, CPU features, frame pointers, PIC and small code
model, unwind policy, sections, symbols and references. Before consulting
the fusion cache, it recompiles the IR and checks the fingerprint covering
the rustc member, IR and generated code. Rust globals and callbacks remain
visible. Both links must agree on exports, loaded members, constructors,
metadata and ordered libraries.

Precompiled `std`, the runtime and allocator stay native. Inline assembly,
exception personalities, unsupported groups or incompatible options leave
the affected unit native with a diagnostic in `auto`. Use `required` to
reject such a fallback. If the Rust IR capture worker times out or panics,
`auto` names the module and uses rustc's original object. Both `required`
and `--require-inline` fail with the module name. The next build retries
capture without a clean. I/O errors still fail the build in every mode.
On these arm64 targets, a Rust entry that directly depends on C++ can
also participate through the archive index. Exit status conversion and
standard output cleanup stay in the native runtime.

Swift native LTO can fuse scalar, plain enum and variant contracts.
On arm64 macOS, executables with Swift reflection or class metadata
(such as `__swift5_fieldmd` and `__objc_const`) can also inline small,
stateless C, C++, Zig and eligible Objective-C or Objective-C++ functions.
Hub imports direct calls with a unique definition, matching scalar ABI
and compatible CPU features. Only the caller is rebuilt. The provider,
contracts and linker roots stay in place, including the native paths for
errors and resource transfers.

The replacement must preserve metadata bytes, section attributes, ordered
relocations, alternate entries and strong and weak definitions. Hub repeats
these checks on cache hits. An unknown metadata relocation or a mismatch
keeps the original objects in `auto` and fails the requested optimization
in `required` or with `--require-inline`.

In `link.json`, `bodies[].status` distinguishes `merged`, `imported` and
`native`. For selective import, `edges` lists the original callers,
provider symbols and reasons for calls left native. An imported caller
can still have native calls. Use `--require-inline` to check a particular
probe against the reference and final images. For example,
`--require-inline app.probe=dsp.gain` requires both participants, a direct
call in the reference probe and a straight-line return in the final probe.
A retained pool still makes runtime calls, so inspect its imported edge
instead of requesting this stricter proof.

For Swift, Forge asks `swiftc -###` for an object-only link. An unfamiliar
plan goes back to the original Swift driver with a diagnostic. The native
optimizer compares the reference and candidate links, including loaded
objects, constructors, ordered libraries and Apple metadata.

### Run the macOS example

The [player fixture](../crates/forge-tool/tests/forge_hub/player/forge.toml)
calls Zig directly from Swift and through a Rust function that also uses C.
From that directory, `forge run` prints 14 and `forge run -- sample` prints 20.
Change the gain factor in `dsp/main.zig` from 3 to 4, then run
`forge run --explain-misses`. The result is 16. The Swift and Rust objects
stay cached.

Restore the factor and run
`forge build --release --require-inline app.probe=dsp.gain`.
Add `--require-inline app.chain=core.score` to the same command to
check the second probe through Rust, Zig and C on arm64.
Each probe must call or tail-call the requested symbol in the reference
image and return without a call or branch after fusion. The check uses
`otool` on macOS or `objdump` on arm64 GNU/Linux. Use an unambiguous Swift
caller or a retained C-linkage function in the entry module.

## Scope

Native modules target the host on macOS, GNU/Linux and Windows x64
(MinGW), with baseline CPU. Script entries require macOS or GNU/Linux.
Windows looks for
GCC, Clang or cc and uses ar or llvm-ar to create archives. Set CC and AR
to override these choices. Rust modules require both Forge and rustc for
`x86_64-pc-windows-gnu` because the GNU linker cannot use the MSVC runtime
library list. The `forge` and `forge-hardened` allocator profiles also
require a GNU/MinGW build of Forge, even for C-only graphs. Published Windows
releases are MSVC-only, so these users currently need to build Forge from
source with GNU/MinGW. Zig modules
have not yet been tested on Windows.

Windows rebuilds modules on each invocation
until native compiler fingerprinting and header tracking are available. Rust modules form independent rlibs and one runtime
archive. A Rust executable uses a native launcher for a synchronous `main`.
The launcher uses `include!` for the entry file, so put inner documentation
(`//!`) and inner attributes (`#![...]`) in separate modules. The runner
preserves `ExitCode` values and reports signals as 128 plus the signal number.
Setting `ZIG_LIB_DIR` disables local and shared caching of Zig objects.
Cargo packages, cross compilation and asynchronous
calls are outside this subset. Zig imports and embedded files must be literal
paths inside the project. Hub does not track files included with `.incbin`
in Zig `asm` or Rust `global_asm!`. Changes to those files alone can leave
cached objects stale. Each native link resolves its libraries again.
