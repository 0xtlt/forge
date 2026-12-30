# Go with Forge

Put a Go release (1.24 or newer) on `PATH` and run the usual commands from
a Go module. On Linux and macOS, `forge go` uses Forge by default for
supported `arm64` and `amd64` builds.

```sh
forge go version
forge go build ./...
forge go --forge-explain test ./...
forge go run ./cmd/app
```

## The first build

For `build`, `test`, `run`, `install` and `vet`, Forge looks for a
[matching compiler package](go-toolchains.md#resolution-and-verification).
If none is available, it can build a compiler from the local Go sources
using an overlay. This leaves `GOROOT` intact. Subsequent builds reuse
the compiler. Queries such as `forge go env`, help and dry runs skip this
setup by default.

Go plans the build, manages the runtime and passes eligible functions to
Forge. The standard library and unsupported functions stay with Go. If
compiler setup fails, Forge reports the reason and uses Go's compiler with
the store. Use `--forge-explain` to see which work Forge performed.

## Choose a mode

Place Forge options before the Go subcommand. A command-line mode takes
precedence over `FORGE_GO`, then `FORGE_GO_MODE`.

| Command | Behavior |
|---|---|
| `forge go build ./...` | Use Forge code generation where supported and cache package outputs. |
| `forge go --forge-mode=cache build ./...` | Keep Go's code generation and use the store without preparing a compiler. |
| `forge go --forge-mode=off build ./...` | Run Go with its original environment. |

Go identifies cache entries through `GOCACHEPROG`. If you already set a
cache helper, Forge respects that choice. With `-trimpath`, builds in
different checkouts can reuse more package outputs.

## Rebuilding after an edit

On Apple Silicon, eligible internal links can reuse a previous layout
after a same-length string edit, including strings longer than eight bytes.
Forge verifies the old image, object references, content keys and affected
instructions. An edit that changes sharing or layout requires a full link.
See [esbuild with Go 1.27.5](benchmarks.md#go) for the measured edits and
[the CLI reference](cli.md#forge-go) for the exact limits.

For mixed-language projects, see [Go packages and cgo in Forge Hub](hub.md#go-packages-and-cgo).
