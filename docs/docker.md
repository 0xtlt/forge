# Docker images

`forge docker` writes a multi-stage Dockerfile and builds it. The dependency layer stays cached until a manifest, `Cargo.lock`, or the recorded build configuration changes. Inside the Linux container, your code is compiled by the Forge backend, not by LLVM.

```sh
forge docker init      # Dockerfile + .dockerignore: static musl binary on distroless, non-root
forge docker build     # docker build with BuildKit, tagged <package>:latest
```

The same Dockerfile builds for `linux/arm64` and `linux/amd64` (`forge docker build --platform linux/amd64`). Both are native Forge hosts (`aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu`), so the build container runs Forge itself.

## Commands

| Command | Purpose |
|---|---|
| `forge docker init` | Write the `Dockerfile` and `.dockerignore` |
| `forge docker build` | Run `docker build` with `DOCKER_BUILDKIT=1` |
| `forge docker prepare` | Write `recipe.json`: manifests, lockfile and target paths, with no source contents |
| `forge docker cook` | Build only the recipe's dependencies |

You normally run only `init` and `build`. The generated Dockerfile calls `prepare` and `cook` itself.

### `forge docker init`

```sh
forge docker init [--target musl|gnu|TRIPLE] [--base scratch|distroless|alpine|debian]
                  [--bin NAME] [--port PORT] [--manifest-path PATH] [--llvm]
                  [--output PATH] [--force]
```

| Option | Default | Meaning |
|---|---|---|
| `--target` | `musl` | `musl`: a static executable for the image's architecture, linked with `rust-lld`. `gnu`: glibc. Or a full triple |
| `--base` | `distroless` | Runtime image (see below) |
| `--bin` | the only binary, or `default-run` | Binary to ship |
| `--port` | none | Adds `EXPOSE PORT` |
| `--llvm` | off | Compile with LLVM. The image then builds only `forge` (for the store and `cook`), not the backend |
| `--output` | `Dockerfile` | Where to write |
| `--force` | off | Overwrite existing files |

Runtime images:

| `--base` | musl (static) | gnu (glibc) |
|---|---|---|
| `scratch` | `scratch` | refused (needs a static binary) |
| `distroless` | `gcr.io/distroless/static-debian12:nonroot` | `gcr.io/distroless/cc-debian12:nonroot` |
| `alpine` | `alpine:3.20` | refused (no glibc) |
| `debian` | `debian:bookworm-slim` | `debian:bookworm-slim` |

The runtime stage holds the stripped executable at `/usr/local/bin/<bin>` and CA certificates, and runs as a non-root user (`65534` on `scratch`, `nonroot` on distroless, `app` on alpine and debian).

### `forge docker build`

```sh
forge docker build [-t TAG] [-f DOCKERFILE] [--platform P] [--forge-src DIR|GIT] [CONTEXT] [-- <docker args>...]
```

The default tag is `<package>:latest` and the default context is `.`. Options for `docker build` itself go after `--`.

The image builds Forge from the `FORGE_SRC` build argument (default `https://github.com/0xtlt/forge.git#main`). `--forge-src DIR` builds it from a local checkout instead, passed as a build context. Use a clean checkout, because its `target/` would be sent to Docker too. To build from a private repository, pass a token:

```sh
forge docker build -- --secret id=GIT_AUTH_TOKEN,env=GITHUB_TOKEN
```

### `forge docker prepare` / `cook`

```sh
forge docker prepare [--recipe-path recipe.json] [--manifest-path PATH]
forge docker cook    [--recipe-path recipe.json] [--release] [--profile P] [--target TRIPLE]
                     [--bin NAME] [-p PKG] [--features F] [--all-features] [--no-default-features]
                     [--locked] [--offline] [--frozen] [--target-dir DIR] [--llvm] [--no-build]
```

`cook` recreates the workspace from the recipe with empty sources, builds it, and then removes the stubs and everything compiled from them. Only the dependencies remain. It never replaces a file that already exists. `--no-build` writes the skeleton only.

## How the Dockerfile works

The stages split the build the way `cargo-chef` does:

1. **`forge-src` -> `forge-toolchain` -> `forge-build` -> `forge`**: install `FORGE_TOOLCHAIN` (the nightly the backend links against) in `RUST_IMAGE` (default `rust:1-bookworm`). Then build `forge` and `librustc_codegen_forge.so` with its `rustc-dev` component and run `forge setup --backend`. `forge doctor` fails the build if rustc cannot load the backend. Forge's checkout and its `target/` (a cache mount) never enter the image.
2. **`planner`**: `forge docker prepare` writes `recipe.json`, which contains the manifests, `Cargo.lock`, `.cargo/config.toml`, `rust-toolchain.toml` and the path of every target. It contains no source file contents, so editing `src/main.rs` produces the same bytes and Docker keeps the next layer.
3. **`builder`**: `rustup target add` installs the target's standard library. `forge docker cook --release` builds the dependencies. Then `COPY . .` and `forge build --release` compile only your workspace crates.
4. **`runtime`**: the stripped executable and CA certificates on the chosen base, as a non-root user.

### BuildKit cache mounts

The `cook` and `build` steps mount three caches. They survive lockfile changes, so a new dependency only compiles what is new:

```dockerfile
RUN --mount=type=cache,id=forge-store,target=/root/.forge/store \
    --mount=type=cache,id=cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=cargo-git,target=/usr/local/cargo/git \
    forge docker cook --release ...
```

Forge's own build uses `id=forge-src-target` for its `target/`.

## Forge vs `--llvm` images

| | Default | `--llvm` |
|---|---|---|
| Code generation in the image | Forge backend (`librustc_codegen_forge.so`) | LLVM |
| Toolchain | `FORGE_TOOLCHAIN` nightly + `rustc-dev` | The image's own toolchain |
| Shared store, `cook` and cached layers | yes | yes |
| Image build time for the toolchain stage | Longer (builds the backend once, then cached) | Shorter (builds `forge` only) |

Both variants produce the same kind of static `musl` executable. Use `--llvm` when a dependency needs an LLVM-only feature (sanitizers, control-flow guard), or to compare binaries.

## Minimal static images

The defaults produce a static `musl` binary on `distroless/static` running as `nonroot`. For the smallest possible image:

```sh
forge docker init --base scratch --port 8080
forge docker build -t myapp:latest
docker run --rm -p 8080:8080 myapp:latest
```

A `scratch` image contains your executable and the builder's CA bundle (`/etc/ssl/certs/ca-certificates.crt`), and runs as user `65534:65534`. It has no shell and no libc.

## Verifying the setup

`scripts/linux/docker-native.sh [FORGE]` (with `FORGE_LINUX_ARCH=amd64` for x86-64) runs a real `docker build` of a small crate from your checkout. It checks that:

- the image builds and installs the backend, and `forge doctor` passes inside it
- `cook` and `forge build` compile without `--llvm`, and the binary differs from the `--llvm` build
- editing `src/main.rs` keeps `recipe.json` and the `cook` layer cached
- the `scratch` image runs

It removes its buildx builder, cache mounts and images afterwards.
