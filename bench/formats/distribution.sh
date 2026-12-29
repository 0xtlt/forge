#!/usr/bin/env bash
# Package the entire release graph and run ordinary Cargo and store consumers.
set -euo pipefail
out=$(realpath -m "$1")
repo=$(realpath "${2:-.}")
mkdir -p "$out/packages"
cd "$repo"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
unset CARGO_TARGET_DIR RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" FORGE_THREADS=2 FORGE_JOBS=2 FORGE_CODEGEN_THREADS=2
export FORGE_SCHEDULER=0 FORGE_HOME="$tmp/home" FORGE_NO_LLVM_FALLBACK=1
forge="$repo/target/release/forge"
packages=(forge-rt forge-serde-derive forge-serde forge-json forge-yaml forge-toml forge-std forge-std-json)
args=()
for crate in "${packages[@]}"; do
    args+=(-p "$crate")
    cargo package --locked --offline --list -p "$crate" > "$out/packages/$crate.list"
    grep -qx LICENSE-APACHE "$out/packages/$crate.list"
    grep -qx LICENSE-MIT "$out/packages/$crate.list"
done
cargo package --locked --offline --target-dir "$tmp/dist" "${args[@]}"
(
    cd "$tmp/dist/package"
    sha256sum ./*.crate > "$out/packages/archives.sha256"
    test "$(wc -l < "$out/packages/archives.sha256")" -eq 8
    mkdir -p "$out/registry"
    cp ./*.crate "$out/registry/"
    cp -R tmp-registry/index "$out/registry/"
    cd "$out/registry"
    sha256sum -c "$out/packages/archives.sha256"
)
# Compile the published manifests against Cargo's temporary local registry.
# This checks the versions, licenses and packaged contents without publishing.
mkdir -p "$tmp/registry/"{src,.cargo}
cd "$tmp/registry"
cat > .cargo/config.toml <<EOF
[source.crates-io]
replace-with = "packaged"
[source.packaged]
local-registry = "$tmp/dist/package/tmp-registry"
EOF
cat > Cargo.toml <<'EOF'
[package]
name = "stock-consumer"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
forge-std = "=0.3.0"
# Enable the same test gates as forge-std's default format selection.
[features]
default = ["json", "yaml", "toml"]
json = []
yaml = []
toml = []
EOF
python3 -B - "$repo" <<'PY'
from pathlib import Path
import re, sys
doc = (Path(sys.argv[1]) / "docs/serialization.md").read_text()
examples = re.findall(r"\x60{3}rust\n(.*?)\x60{3}", doc, re.S)
programs, snippets = [], []
for block in examples:
    (programs if re.search(r"^fn main\s*\(", block, re.M) else snippets).append(block)
if len(programs) < 3 or len(snippets) < 2:
    raise SystemExit("Missing executable examples or library snippets in serialization.md")
Path("src/main.rs").write_text(programs[0])
Path("examples").mkdir()
for i, program in enumerate(programs[1:], 2):
    Path(f"examples/doc{i}.rs").write_text(program)
Path("src/lib.rs").write_text("#![allow(dead_code)]\n" + "\n".join(
    f"mod snippet{i} {{\n{block}\n}}" for i, block in enumerate(snippets)
))
PY
cp src/main.rs "$tmp/all-formats.rs"
run_examples() {
    local toolchain=$1 example
    cargo +"$toolchain" run --offline --locked
    for example in examples/*.rs; do
        cargo +"$toolchain" run --offline --locked --example "$(basename "$example" .rs)"
    done
}
mkdir tests
cp "$repo/crates/forge-std/tests/"{formats,attributes}.rs tests/
(
    export CARGO_HOME="$tmp/fresh-cargo"
    cargo +1.85.0 generate-lockfile --offline
    for toolchain in 1.85.0 stable; do
        cargo +"$toolchain" -V
        cargo +"$toolchain" tree --offline --locked | tee "$out/packages/registry-$toolchain.tree"
        run_examples "$toolchain"
        cargo +"$toolchain" test --offline --locked
    done
    python3 -B - <<'PY'
import tomllib
from pathlib import Path
pkgs = tomllib.loads(Path("Cargo.lock").read_text())["package"]
deps = [p for p in pkgs if "source" in p]
assert len(deps) == 7
assert all(p["name"].startswith("forge-") and p["version"] == "0.3.0" for p in deps)
PY
    # Keep a portable, offline reproduction of the published consumer.
    mkdir -p "$out/consumer"
    cp -R Cargo.toml Cargo.lock src examples tests .cargo "$out/consumer/"
    sed -i 's|^local-registry = .*|local-registry = "../registry"|' "$out/consumer/.cargo/config.toml"
    (
        mkdir -p "$tmp/portable"
        cp -R "$out/consumer" "$out/registry" "$tmp/portable/"
        cd "$tmp/portable/consumer"
        CARGO_HOME="$tmp/portable-home" cargo +1.85.0 test --offline --locked
        CARGO_HOME="$tmp/portable-home" run_examples 1.85.0
        echo "Portable registry and consumer passed with a separate Cargo home."
    )
    rm -r tests examples
    rm src/lib.rs
    # Check the minimal graph and dependency alias outside the workspace.
    sed -i 's/^forge-std = .*/kit = { package = "forge-std", version = "=0.3.0", default-features = false }/' Cargo.toml
    cat > src/main.rs <<'EOF'
#[derive(kit::Serialize, kit::Deserialize)]
#[forge(crate = "kit")]
struct Alias { text: kit::str::CompactStr }
fn main() { assert_eq!(Alias { text: "ok".into() }.text, "ok"); }
EOF
    cargo +1.85.0 run --offline
    cargo +stable tree --locked --offline | tee "$out/packages/minimal.tree"
    ! grep -Eq 'forge-(json|yaml|toml) |syn |quote |proc-macro2 ' "$out/packages/minimal.tree" || exit 1
    sed -i 's/text: kit::str/#[forge(aliass = "typo")] text: kit::str/' src/main.rs
    if cargo +stable check --offline --locked > "$out/packages/diagnostic.log" 2>&1; then
        echo "unknown forge option accepted" >&2
        exit 1
    fi
    grep -F "unsupported #[forge] option 'aliass'" "$out/packages/diagnostic.log"
)
# Verify a real Serde derive alongside both Forge derives. These registry
# dependencies exist only in this compatibility probe.
mkdir -p "$tmp/compat/src"
cd "$tmp/compat"
cat > Cargo.toml <<EOF
[package]
name = "coexistence"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
serde = { version = "=1.0.230", features = ["derive"] }
serde_json = "=1.0.157"
forge-std = { path = "$repo/crates/forge-std", default-features = false, features = ["json"] }
EOF
cat > src/main.rs <<'EOF'
use forge_std::json;
#[derive(serde::Serialize, serde::Deserialize, forge_std::Serialize, forge_std::Deserialize, Debug, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Event<'a> {
    #[serde(borrow, alias = "type")]
    event_type: &'a str,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    details: Option<String>,
}
fn main() {
    let source = r#"{"type":"push"}"#;
    let a: Event = serde_json::from_str(source).unwrap();
    let b: Event = json::from_str(source).unwrap();
    assert_eq!(a,b);
    assert_eq!(serde_json::to_string(&a).unwrap(), json::to_string(&b).unwrap());
}
EOF
cargo +stable run --offline
# Each configuration gets an empty store and a new consumer target.
for mode in all json yaml toml dev-yaml; do
    profile=(--release)
    dir=release
    expected=5
    modules=("$mode")
    case "$mode" in
        all) modules=(); expected=7 ;;
        dev-yaml) modules=(yaml); profile=(); dir=debug ;;
    esac
    export FORGE_STORE="$tmp/store-$mode"
    mkdir -p "$tmp/$mode/src"
    cd "$tmp/$mode"
    sed '/^\[dependencies\]/,$d' "$tmp/registry/Cargo.toml" > Cargo.toml
    if [[ "$mode" = all ]]; then
        cp "$tmp/all-formats.rs" src/main.rs
    else
        cat > src/main.rs <<EOF
use forge_std::{${modules[0]} as codec, CompactStr, Serialize, Deserialize};
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Event { id: CompactStr }
fn main() -> forge_std::Result<()> {
    let event = Event { id: "7".into() };
    assert_eq!(codec::from_slice::<Event>(&codec::to_vec(&event)?)?, event);
    Ok(())
}
EOF
    fi
    sha256sum Cargo.toml src/main.rs > "$tmp/before"
    echo "Store configuration $mode"
    "$forge" std warm "${profile[@]}" "${modules[@]}"
    sha256sum -c "$tmp/before"
    test ! -e forge-libs
    test ! -e Cargo.lock
    test ! -e target
    "$forge" std add "${modules[@]}"
    cargo tree --locked --offline --prefix none | sort -u > "$out/packages/$mode.tree"
    test "$(awk '/^forge-.* v0.3.0 / {print $1}' "$out/packages/$mode.tree" | sort -u | wc -l)" -eq "$expected"
    "$forge" build "${profile[@]}" --no-llvm-fallback --offline --locked 2>&1 | tee "$out/packages/store-$mode.log"
    grep -Fq "$expected units from the store" "$out/packages/store-$mode.log"
    "./target/$dir/stock-consumer"
    cargo +stable run "${profile[@]}" --target-dir ordinary --locked --offline
done
echo "All packages, consumers and store configurations passed."
