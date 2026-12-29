# Go compiler packages

[`forge go build`](go.md) uses Forge code generation by default. Packaging is optional.
With no matching package, Forge builds a private compiler from the local Go
sources. If setup fails, Go compiles in cache mode and Forge reports the reason.
Use `forge go --forge-mode=cache build` to skip compiler setup.

For mixed projects, see [Go packages and cgo in Forge Hub](hub.md#go-packages-and-cgo).

Install Go and put its own bin directory first on `PATH`. The packaging tool
requires Python 3 and a Forge binary built from this checkout. On Apple
silicon, the following commands build and verify the package for Go 1.27.5.

```sh
export PATH="$(mise where go@1.27.5)/bin:$PATH"
go version
cargo build --locked --release -j2 -p forge-tool
scripts/forge-go-compile package --forge target/release/forge
scripts/forge-go-compile verify --forge target/release/forge
export PATH="$PWD/target/release:$PATH"
```

Then run the build from a Go module.

```sh
forge go --forge-explain build ./...
```

The default root is `~/.cache/forge/go-toolchains`. Use
`--root /opt/forge/bin/go-toolchains` for a distribution next to Forge.
Pass `--version go1.x.y` to require another supported Go release. Run the
packager on each host platform. It refuses to overwrite a package.

## Resolution and verification

The package directory is named with GOVERSION, GOHOSTOS and GOHOSTARCH,
for example `go1.27.5-darwin-arm64` or `go1.27.5-linux-amd64`.
The compiler runs on the host. A compiler specialized for the host cannot
replace a cross compiler. The overlay recipe distinguishes these builds.

1. An explicit `FORGE_GO_SDK` must name an absolute package directory or
   its parent. It overrides all automatic locations.
2. With no override, Forge searches `go-toolchains` next to the executable,
   then `$XDG_CACHE_HOME/forge/go-toolchains` and
   `$HOME/.cache/forge/go-toolchains`. Relative roots are ignored.
3. On a miss Forge reuses or builds the overlay locally from the selected
   GOROOT. An unsupported toolchain or an overlay build failure keeps the
   original Go compiler. Use `--forge-explain` to see the selected path.

`forge go --forge-install-compiler /absolute/new-directory` remains available
for a single installation. Its manifest now records SHA-256, BLAKE3, size,
the platform, the overlay key and the SHA-256 of the distribution's
`VERSION`, `go.env`, `go`, `compile`, `asm` and `link`. The overlay key covers
all source files read for patching and every addition and patch. This permits
moving a package between identical installations. A different tool or
patched source invalidates it. The package contains no application objects
or Go build cache. Older manifests need repackaging.

Treat the package, its parent directories and Forge's cache as trusted
installation paths. Verify the publisher of any downloaded archive before
installing it. Checksums alone cannot establish provenance. The binary and
manifest must be regular files owned by the current user or root, with no
group or world write access. Forge caches checksum validation outside the
package under `FORGE_HOME/go-overlays`. Reuse requires the same expected
SHA-256 and settled file identity, including inode, device, size, mtime and
ctime. The verify command recomputes checksums with an empty private cache.

## Native Go driver

On Go 1.27.5 darwin/arm64 the local bootstrap and the installer build
a native driver (`forge-go`), assembler (`forge-go-asm`) and linker
(`forge-go-link`) alongside the compiler in one private Go build.
Preparing the extra tools costs time and disk space on the first run.
No standard library or project archives survive in the overlay or package.
The manifest binds each tool to its size, SHA-256 digest and exact overlay
recipe. Unrecognized sources keep ordinary Go tools. A missing, altered or
incompatible component invalidates an installation. A local overlay can
still use its independently checked compiler with the original Go driver.

Both bootstrap paths check the official `-V=full` responses for the release's
compiler, assembler and linker. The driver can then answer these queries
directly while all three checksums still match and experiments are unchanged.
Standard library assembly with default flags runs in one assembler process
per build over private pipes. Each request gets fresh flags, lexer input,
link context and output. A failed request or a diagnostic makes the driver
retry with the original assembler and use it for the rest of the build.
Project assembly and custom assembler options always use Go's own tool.

For ordinary internal PIE links the native linker increases the zlib
compression level for DWARF frame and line records. It preserves the
uncompressed sections. Go continues to handle relocations, build IDs and
signatures. The identities of the extra tools enter the Forge cache key.
Unsupported links continue through Go's original linker.

An ordinary native `build` in Forge mode can use this driver with a direct
Go installation and Forge's own cache and tool wrapper. The selected
GOROOT must match the verified installation. Automatic selection still
goes through Go. A user Go settings file, custom launcher, instrumentation
or unsupported flags keep the original driver. Go decides whether to enable
cgo. External links keep the original linker.

Cache mode can reuse a local driver that Forge mode already prepared.
It dispatches the original compiler, assembler and linker, and starts no
code generation worker. Without a local driver it keeps the ordinary
tool wrapper. Cache mode never builds or installs tools.

Ready actions with a longer chain of pending source work run first.
Go still owns the dependencies, concurrency limit, build IDs and compiler
arguments. Within a large standard package up to four workers compute
Go's file hashes, then feed them into the action ID in the original order.
The driver dispatches compilers and assemblers directly, retaining the
wrapper for linking. If neither GOGC nor GOMEMLIMIT is set, compiler
children use GOGC=off with a soft memory limit of 240 MiB. The single
runtime package uses the original profile-optimized compiler with a
768 MiB target. These settings trade memory for fewer garbage collections.
The application and Go launcher keep their runtime settings.

Every bootstrap attempt preserves explicit GOGC and GOMEMLIMIT settings.
With neither set, the combined private tools build uses GOGC=off with a
soft limit per process of 768 MiB from 16 GiB of RAM, 512 MiB from 12 GiB,
and 256 MiB below that or when memory detection fails. A compiler-only
build or retry uses Go's own defaults in that case.

The driver starts up to one compiler per execution slot ahead of the
package it will compile. The process initializes its runtime, then waits on
a private pipe for its directory, environment and arguments. It compiles
one package and exits. Once its outputs are closed it reports success, so
the driver can continue while the kernel takes the process down. The number
of waiting processes never exceeds the number of packages left, and EOF ends
them with the driver. The verified compiler also compiles ordinary
standard packages with default flags and no Forge code generation.
Their archives are identical to the release compiler's.
After any error the original compiler compiles the package again.

One code generator listens on a Unix socket in the private Go work directory.
Each compiler has a private stream and opens a second stream only when
backend threads overlap. Closing the driver's pipe ends the worker,
including when the driver dies. Long paths, independent PGO profiles and
connection failures use the per-compiler helper. A failed exchange invalidates
the entire package and the original compiler rebuilds it. Cache writes for
completed archives run in the background with at most two open archives.
The driver names an archive in its private work directory and the cache
helper clones it, then computes both digests from the clone. If the helper
refuses, the driver sends the bytes with an ordinary put. Small entries, such
as module indexes, do not wait for their answer.
The driver waits for all writes before closing GOCACHEPROG and exiting.
Diagnostic flags, custom tool wrappers and forced rebuilds retain the original
launcher and tool path.
