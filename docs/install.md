# Installing Forge

Forge ships prebuilt binaries and codegen plugins for **macOS (Apple Silicon)** and **Linux (x86-64 and arm64, glibc 2.28 or newer)**, plus experimental prebuilt support for **Windows x64 MSVC**.

## macOS and Linux

On Linux, run `getconf GNU_LIBC_VERSION` to check your glibc version. Release builds check the CLI and all four bundled plugins for newer glibc requirements and smoke-test the unpacked archive on glibc 2.28. Releases up to and including v0.3.0 require a newer glibc.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
```

The script downloads the release archive and `SHA256SUMS.txt`, checks the archive SHA-256 (stopping on a mismatch), unpacks `forge` and the prebuilt Rust plugins (`1.101.0`, `1.100.1`, `1.99.1` stable, plus `nightly-2026-11-13`) into `~/.forge`, installs Rust `1.101.0` via rustup if missing, runs `forge setup`, and prints the `PATH` line to add.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --version v0.3.0
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --nightly
```

Environment variables `FORGE_VERSION` (`v0.3.0`, `latest`, `nightly`), `FORGE_HOME` (default `~/.forge`), and `FORGE_REPO` control the same options.

### Upgrading and inspecting

```sh
forge self-update            # latest stable release
forge self-update --nightly  # latest nightly channel, or --version v0.3.0
forge self-update --check    # compare installed vs available versions
forge --version              # Forge version and wrapped cargo version
forge doctor                 # verify installation and backend plugins
```

### Using Foundry's `forge` alongside Forge

`install.sh` and `install.ps1` install an `rforge` alias alongside `forge` in `~/.forge/bin`, so `rforge build`, `rforge doctor`, and `rforge self-update` work with no `PATH` conflict.

To avoid creating `forge` in `~/.forge/bin` at all, install under a custom binary name:

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --bin-name rforge
```

On Windows PowerShell, pass `-BinName rforge` (or set `$env:FORGE_BIN_NAME = 'rforge'`). Later `rforge self-update` updates the binary in place without creating `forge`.

## Tool managers (`mise`, `ubi`, ...)

A tool manager that installs a single binary from the GitHub release (such as `mise use ubi:0xtlt/forge` or mise's `github:` backend) installs only the `forge` CLI without its codegen backend. Run `forge setup` once after installing:

```sh
forge setup    # downloads this release's backend, checks signature + SHA-256, installs in ~/.forge
forge doctor
```

`forge setup` checks the release's OpenSSH signature of `SHA256SUMS.txt` against [`keys/allowed_signers`](../keys/allowed_signers) and the archive SHA-256 before installing into `~/.forge/backend`. After upgrading `forge` via your tool manager, run `forge setup --download` to refresh the backend plugin. Pass `--no-download` (or `FORGE_OFFLINE=1`) to stay offline, or `--backend PATH` to register a locally built plugin.

## Windows

### Recommended (WSL2)

Install the prebuilt Linux binary inside WSL2 from PowerShell:

```powershell
wsl -e sh -c "curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh"
```

### Native Windows x64 MSVC (experimental, prebuilt)

Requires rustup's `x86_64-pc-windows-msvc` toolchain and the Visual Studio C++ build tools:

```powershell
irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
```

Pin a version or track nightly:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -Version v0.3.0
```

`install.ps1` verifies the archive SHA-256, unpacks `forge.exe` and prebuilt backends into `%USERPROFILE%\.forge`, installs Rust `1.101.0` if missing, runs `forge setup`, and prints the `PATH` command.

### Native Windows x64 MSVC (experimental, from source)

```powershell
rustup toolchain install nightly-2026-11-13 --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
.\target\release\forge.exe setup
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
forge doctor
```

Forge unwinds on MSVC with `__CxxFrameHandler3` funclets (`panic = "unwind"`). See [Engineering notes: Windows x64 MSVC](engineering-notes.md#windows-x64-msvc).

### Native Windows x64 GNU (experimental, from source)

Requires a MinGW-w64 GNU toolchain (`x86_64-pc-windows-gnu`):

```powershell
$tc = 'nightly-2026-11-13-x86_64-pc-windows-gnu'
rustup toolchain install $tc --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
$env:RUSTUP_TOOLCHAIN = $tc
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
cargo build --release -p rustc_codegen_forge -p forge-tool
.\scripts\windows\package-release.ps1 -Destination .\target\forge-dist
.\target\forge-dist\forge.exe setup
```

See [Engineering notes: Windows x64 GNU](engineering-notes.md#windows-x64-gnu).

## Building from source

`rust-toolchain.toml` pins `nightly-2026-11-13` for developing Forge. Prebuilt releases also ship plugins for stable Rust `1.101.0`, `1.100.1`, and `1.99.1` (build locally with `RUSTC_BOOTSTRAP=1 cargo +<version> build --release -p rustc_codegen_forge --target-dir target-stable` and register via `forge setup --backend target-stable/release/librustc_codegen_forge.{dylib,so}`).

```sh
git clone https://github.com/0xtlt/forge.git && cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup
forge doctor
```

## Nix (Flakes)

Run directly, install into your profile, or add as a flake input (supports x86-64 Linux, ARM64 Linux, and Apple Silicon macOS):

```sh
nix run github:0xtlt/forge -- --forge-version
nix run github:0xtlt/forge -- build --release
nix profile add github:0xtlt/forge
```

In a project `flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    forge.url = "github:0xtlt/forge";
  };

  outputs = { nixpkgs, forge, ... }: {
    devShells.x86_64-linux.default =
      let pkgs = import nixpkgs { system = "x86_64-linux"; overlays = [ forge.overlays.default ]; };
      in pkgs.mkShell { packages = [ pkgs.forge ]; };
  };
}
```

`packages.<system>.default` (and `pkgs.forge` from `overlays.default`) bundles `forge`, `librustc_codegen_forge`, and pins the bundled nightly toolchain via `FORGE_CARGO`/`FORGE_RUSTC`/`FORGE_BACKEND`. Use `forge-unwrapped` to select a custom toolchain or respect a project's `rust-toolchain.toml`. The Nix package disables `forge self-update`.

## Developing Forge

Use the [mise](https://mise.jdx.dev/) tasks (`mise run dev`, `mise run test`, `mise run build`, `mise run clean`) or enter `nix develop`.

When bumping the nightly pin in `rust-toolchain.toml`, run `nix flake check --all-systems --no-build` to verify flake inputs. If the nightly is not in the current pin, run `nix flake update rust-overlay`, commit the updated `flake.lock`, and re-run `nix flake check`.
