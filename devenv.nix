{ pkgs, lib, config, inputs, ... }:
let
  rustPkgs = pkgs.extend inputs.rust-overlay.overlays.default;
  toolchainToml = lib.importTOML ./rust-toolchain.toml;
  toolchain = (rustPkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml).override {
    extensions = toolchainToml.toolchain.components ++ [
      "clippy"
      "rust-analyzer"
      "rustfmt"
    ];
    targets = [
      "wasm32-wasip1"
      "wasm32-unknown-unknown"
    ];
  };
in
{
  name = "forge";

  languages.rust = {
    enable = true;
    toolchainPackage = toolchain;
  };

  packages = with pkgs; [
    nodejs_22
    python3
    python3Packages.pyyaml
    shellcheck
  ];

  env = {
    RUST_SRC_PATH = "${toolchain}/lib/rustlib/src/rust/library";
    CARGO_INCREMENTAL = "0";
  };

  tasks = {
    "forge:dev" = {
      description = "Build the debug CLI and compiler backend";
      exec = "cargo build --workspace --locked --target-dir target";
    };
    "forge:test" = {
      description = "Run workspace unit, integration and documentation tests";
      exec = "cargo test --workspace --locked --target-dir target";
    };
    "forge:clippy" = {
      description = "Run clippy across the workspace";
      exec = "cargo clippy --workspace --all-targets --locked";
    };
    "forge:build" = {
      description = "Build the release CLI and compiler backend";
      exec = "cargo build --workspace --release --locked --target-dir target";
    };
    "forge:clean" = {
      description = "Remove local build and test artifacts";
      exec = ''
        cargo clean --target-dir target
        cargo clean --target-dir target-plugin
        cargo clean --target-dir rp-target
        rm -rf target-tests
      '';
    };
  };
}
