{
  description = "Forge: drop-in Rust compiler backend & shared build cache (zero LLVM)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
        "x86_64-darwin"
      ];

      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system:
          let
            pkgs = import nixpkgs {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            };
            toolchainToml = pkgs.lib.importTOML ./rust-toolchain.toml;
            toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
            devToolchain = toolchain.override {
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
          f { inherit pkgs system toolchain devToolchain; });

      mkForge = { pkgs, toolchain, wrapToolchain ? true }:
        let
          inherit (pkgs) lib stdenv;
          cargoToml = lib.importTOML ./Cargo.toml;
          pluginExt = if stdenv.hostPlatform.isDarwin then "dylib" else "so";
          pluginName = "librustc_codegen_forge.${pluginExt}";
          rustPlatform = pkgs.makeRustPlatform {
            cargo = toolchain;
            rustc = toolchain;
          };

          unwrapped = rustPlatform.buildRustPackage {
            pname = "forge";
            version = cargoToml.workspace.package.version;

            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./rust-toolchain.toml
                ./crates
                ./tests
              ];
            };

            cargoLock.lockFile = ./Cargo.lock;

            # `forge-tool` integration tests resolve `rustc` as a sibling of `CARGO`
            # and `rustc_codegen_forge` links against the unwrapped toolchain sysroot.
            auditable = false;

            cargoBuildFlags = [
              "-p"
              "forge-tool"
              "-p"
              "rustc_codegen_forge"
            ];

            # `forge-tool` embeds `rust-toolchain.toml` and optional `FORGE_BUILD_*` metadata.
            FORGE_BUILD_CHANNEL = "nix";
            FORGE_BUILD_SHA = self.shortRev or self.dirtyShortRev or "";

            # Tests inspect workspace crates and write cache/store entries under HOME/TMPDIR.
            # Run all workspace tests for compiler crates, and `--lib --bins` for `forge-tool`
            # (its integration tests assume `cargo` and `rustc` live in one directory rather than
            # split Nix store paths, and in the Linux sandbox `/` is owned by uid 65534).
            checkPhase = ''
              runHook preCheck
              export HOME=$(mktemp -d)
              cargo test --workspace --exclude forge-tool --locked --offline --profile release --target ${stdenv.hostPlatform.rust.rustcTargetSpec}
              cargo test -p forge-tool --bin forge --locked --offline --profile release --target ${stdenv.hostPlatform.rust.rustcTargetSpec} -- \
                --skip=front::tests::plugins_other_users_could_replace_are_untrusted \
                --skip=front::tests::standard_directories_are_trusted
              runHook postCheck
            '';

            postInstall = ''
              mkdir -p "$out/backend"
              plugin=$(find target -path '*/release/${pluginName}' -type f | head -n 1)
              if [ -z "$plugin" ]; then
                echo "error: failed to locate built ${pluginName}" >&2
                exit 1
              fi
              install -m 644 "$plugin" "$out/backend/${pluginName}"
            '';

            # Keep `DT_NEEDED` references (e.g. `librustc_driver-<hash>.so`) intact so
            # `forge` can verify the matching compiler library via ELF inspection.
            dontPatchELF = stdenv.hostPlatform.isLinux;

            meta = with lib; {
              description = "Drop-in Rust compiler backend & shared build cache (zero LLVM)";
              homepage = "https://forge.prismsdk.dev/";
              license = with licenses; [ mit asl20 ];
              platforms = systems;
              mainProgram = "forge";
            };
          };
        in
        if !wrapToolchain then
          unwrapped
        else
          pkgs.symlinkJoin {
            name = "forge-${unwrapped.version}";
            paths = [ unwrapped ];
            nativeBuildInputs = [ pkgs.makeWrapper ];
            postBuild = ''
              rm "$out/bin/forge"
              makeWrapper "${unwrapped}/bin/forge" "$out/bin/forge" \
                --set-default FORGE_CARGO "${toolchain}/bin/cargo" \
                --set-default FORGE_RUSTC "${toolchain}/bin/rustc" \
                --set-default FORGE_BACKEND "${unwrapped}/backend/${pluginName}" \
                --suffix PATH : "${lib.makeBinPath [ toolchain stdenv.cc ]}"
            '';
            meta = unwrapped.meta;
          };
    in
    {
      overlays.default = final: prev:
        let
          ro = rust-overlay.overlays.default final prev;
          rustBin = if final ? rust-bin then final.rust-bin else ro.rust-bin;
          toolchain = rustBin.fromRustupToolchainFile ./rust-toolchain.toml;
        in
        {
          forge = mkForge { pkgs = final; inherit toolchain; };
          forge-unwrapped = mkForge { pkgs = final; inherit toolchain; wrapToolchain = false; };
        };

      packages = forAllSystems ({ pkgs, toolchain, ... }:
        let
          forge = mkForge { inherit pkgs toolchain; };
          forge-unwrapped = mkForge { inherit pkgs toolchain; wrapToolchain = false; };
        in
        {
          default = forge;
          inherit forge forge-unwrapped;
        });

      apps = forAllSystems ({ system, ... }: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/forge";
          meta = self.packages.${system}.default.meta;
        };
      });

      devShells = forAllSystems ({ pkgs, devToolchain, ... }: {
        default = pkgs.mkShell {
          name = "forge-dev";
          packages = [
            devToolchain
            pkgs.nodejs_22
            pkgs.python3
            pkgs.python3Packages.pyyaml
            pkgs.shellcheck
          ];

          env = {
            RUST_SRC_PATH = "${devToolchain}/lib/rustlib/src/rust/library";
            CARGO_INCREMENTAL = "0";
          };
        };
      });
    };
}
