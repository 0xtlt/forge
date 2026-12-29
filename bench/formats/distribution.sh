#!/usr/bin/env bash
# Package the entire release graph and run ordinary Cargo and store consumers.
set -euo pipefail
out=$(realpath -m "${1:-target/format-distribution}")
repo=$(realpath "${2:-.}")
mkdir -p "$out/packages"
cd "$repo"
nightly=$(python3 -c 'import tomllib; print(tomllib.load(open("rust-toolchain.toml","rb"))["toolchain"]["channel"])')
toolchains=(1.85.0 stable "$nightly")
export RUSTUP_TOOLCHAIN="$nightly"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
unset CARGO_TARGET_DIR RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" FORGE_THREADS=2 FORGE_JOBS=2 FORGE_CODEGEN_THREADS=2
export FORGE_SCHEDULER=0 FORGE_HOME="$tmp/home" FORGE_NO_LLVM_FALLBACK=1
forge="$repo/target/release/forge"
packages=(
    forge-rt forge-serde forge-serde-derive forge-json forge-std-json forge-yaml forge-toml
    forge-allocator-core forge-allocator-os forge-allocator-abi forge-allocator
    forge-hash forge-time forge-log forge-regex forge-std
)
args=()
for crate in "${packages[@]}"; do
    args+=(-p "$crate")
    cargo package --locked --offline --list -p "$crate" > "$out/packages/$crate.list"
    grep -qx README.md "$out/packages/$crate.list"
    grep -qx LICENSE-APACHE "$out/packages/$crate.list"
    grep -qx LICENSE-MIT "$out/packages/$crate.list"
done
cargo package --locked --offline --target-dir "$tmp/dist" "${args[@]}"
(
    cd "$tmp/dist/package"
    sha256sum ./*.crate > "$out/packages/archives.sha256"
    test "$(wc -l < "$out/packages/archives.sha256")" -eq "${#packages[@]}"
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
allocator_example() {
    cat > src/main.rs <<EOF
use $1::ForgeAlloc;
#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();
fn main() {
    let values: Vec<u64> = (0..1000).collect();
    assert_eq!(values.iter().sum::<u64>(), 499_500);
    assert!(GLOBAL.entropy_quality().is_some());
}
EOF
}
mkdir tests
cp "$repo/crates/forge-std/tests/"{formats,attributes}.rs tests/
(
    export CARGO_HOME="$tmp/fresh-cargo"
    cargo +1.85.0 generate-lockfile --offline
    for toolchain in "${toolchains[@]}"; do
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
    cargo +1.85.0 generate-lockfile --offline
    for toolchain in "${toolchains[@]}"; do
        cargo +"$toolchain" run --locked --offline
    done
    cargo +stable tree --locked --offline | tee "$out/packages/minimal.tree"
    ! grep -Eq 'forge-(json|yaml|toml|hash|time|log|regex) |forge-alloc|syn |quote |proc-macro2 ' "$out/packages/minimal.tree" || exit 1
    sed -i 's/text: kit::str/#[forge(aliass = "typo")] text: kit::str/' src/main.rs
    if cargo +stable check --offline --locked > "$out/packages/diagnostic.log" 2>&1; then
        echo "unknown forge option accepted" >&2
        exit 1
    fi
    grep -F "unsupported #[forge] option 'aliass'" "$out/packages/diagnostic.log"
)
# Both public imports must work without formats or third-party dependencies.
for api in forge-allocator forge-std; do
    mkdir -p "$tmp/registry-$api/src"
    cp -R "$tmp/registry/.cargo" "$tmp/registry-$api/"
    (
        export CARGO_HOME="$tmp/fresh-cargo"
        cd "$tmp/registry-$api"
        sed '/^\[dependencies\]/q' "$tmp/registry/Cargo.toml" > Cargo.toml
        if [[ "$api" = forge-allocator ]]; then
            cat >> Cargo.toml <<'EOF'
forge-allocator = "=0.3.0"
[features]
hardened = ["forge-allocator/hardened"]
EOF
            allocator_example forge_allocator
        else
            cat >> Cargo.toml <<'EOF'
forge-std = { version = "=0.3.0", default-features = false, features = ["alloc"] }
[features]
hardened = ["forge-std/alloc-hardened"]
EOF
            allocator_example forge_std::alloc
        fi
        cargo +1.85.0 generate-lockfile --offline
        python3 -B - "$api" <<'PY'
import sys, tomllib
from pathlib import Path
api = sys.argv[1]
expected = {api, "forge-allocator-core", "forge-allocator-os", "forge-allocator-abi"}
if api == "forge-std":
    expected.update(["forge-rt", "forge-serde", "forge-serde-derive"])
deps = [p for p in tomllib.loads(Path("Cargo.lock").read_text())["package"] if "source" in p]
assert {p["name"] for p in deps} == expected, deps
assert all(p["version"] == "0.3.0" for p in deps)
PY
        cargo tree --locked --offline > "$out/packages/$api-alloc.tree"
        if [[ "$api" == forge-allocator ]]; then
            ! grep -Fq 'proc-macro' "$out/packages/$api-alloc.tree" || exit 1
        fi
        for toolchain in "${toolchains[@]}"; do
            cargo +"$toolchain" run --locked --offline
            cargo +"$toolchain" run --locked --offline --features hardened
        done
    )
done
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
# Exercise the same programs against a registry, the CLI bundle and its store.
# "all" is the historical default of three formats. "full" adds five modules.
modes=(all json yaml toml alloc alloc-hardened hash time log time-log regex full full-hardened)
select_modules() {
    modules=("$1")
    expected=5
    case "$1" in
        all) modules=(); expected=7 ;;
        alloc|alloc-hardened) expected=7 ;;
        log) expected=6 ;;
        time-log) modules=(time log); expected=6 ;;
        full) expected=14 ;;
        full-hardened) modules=(full alloc-hardened); expected=14 ;;
    esac
}

write_consumer() {
    case "$1" in
        all) cp "$tmp/all-formats.rs" src/main.rs ;;
        alloc|alloc-hardened) allocator_example forge_std::alloc ;;
        hash)
            cat > src/main.rs <<'EOF'
use forge_std::hash::{blake3, sha256, Blake3, HashMap, Sha256};
fn main() {
    let mut map = HashMap::default();
    map.insert("key", blake3(b"abc"));
    assert_eq!(map["key"], Blake3::new().update(b"ab").update(b"c").finalize());
    assert_eq!(sha256(b"abc"), Sha256::new().update(b"abc").finalize());
}
EOF
            ;;
        time)
            cat > src/main.rs <<'EOF'
use forge_std::time::{parse_rfc3339, Timestamp};
fn main() {
    let dt = parse_rfc3339("1970-01-01T01:00:00+01:00").unwrap();
    assert_eq!(dt.to_timestamp(), Timestamp::UNIX_EPOCH);
}
EOF
            ;;
        log|time-log)
            cat > src/main.rs <<'EOF'
use forge_std::log::{info, Format, Logger};
fn main() {
    Logger::builder().format(Format::Json).filter("info").init().unwrap();
    info!("request", method = "GET", status = 200u16);
}
EOF
            if [[ "$1" == time-log ]]; then
                sed -i '/fn main() {/a\    assert_eq!(forge_std::time::Timestamp::UNIX_EPOCH.as_unix_secs(), 0);' src/main.rs
            fi
            ;;
        regex)
            cat > src/main.rs <<'EOF'
use forge_std::regex::{Regex, RegexSet};
fn main() {
    let re = Regex::new(r"(?<key>\w+)=(\d+)").unwrap();
    let text = "port=443 retries=3";
    assert_eq!(&re.captures(text).unwrap()["key"], "port");
    assert_eq!(re.replace_all(text, "$key:$2"), "port:443 retries:3");
    assert!(RegexSet::new(["port", "debug"]).unwrap().matches(text).matched(0));
    assert!(Regex::new("target").unwrap().is_match(&format!("{}target", "x".repeat(200))));
}
EOF
            ;;
        full|full-hardened)
            cat > src/main.rs <<'EOF'
use forge_std::{alloc::ForgeAlloc, hash, json, log, regex, time, toml, yaml};
#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();
fn main() {
    let label = "api";
    let quoted = json::to_string(label).unwrap();
    let item: String = yaml::from_str(&quoted).unwrap();
    let doc: toml::Value = toml::from_str("service = 'api'").unwrap();
    assert_eq!(doc["service"].as_str(), Some(item.as_str()));
    assert!(regex::Regex::new("^[a-z]+$").unwrap().is_match(&item));
    let now = time::Timestamp::now();
    log::Logger::builder().filter("info").init().unwrap();
    log::info!("ready", seconds = now.as_unix_secs(), service = item);
    assert_eq!(hash::sha256(item.as_bytes()), hash::sha256(b"api"));
    assert!(GLOBAL.entropy_quality().is_some());
}
EOF
            ;;
        json|yaml|toml)
            cat > src/main.rs <<EOF
use forge_std::{$1 as codec, CompactStr, Serialize, Deserialize};
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Event { id: CompactStr }
fn main() -> forge_std::Result<()> {
    let event = Event { id: "7".into() };
    assert_eq!(codec::from_slice::<Event>(&codec::to_vec(&event)?)?, event);
    Ok(())
}
EOF
            ;;
        *) echo "Unknown module $1" >&2; exit 1 ;;
    esac
}

check_graph() {
    local mode=$1 tree=$2
    cargo tree --locked --offline --no-dedupe --prefix none --format '{p}|{f}' | sort -u > "$tree"
    test "$(awk '/^forge-.* v0\.3\.0/ {print $1}' "$tree" | sort -u | wc -l)" -eq "$expected"
    grep -Fq 'forge-serde-derive v' "$tree"
    case "$mode" in
        all|full|full-hardened|json|yaml|toml) ;;
        *) ! grep -Eq '^forge-(json|yaml|toml) ' "$tree" || exit 1 ;;
    esac
    case "$mode" in
        alloc-hardened|full-hardened)
            test "$(grep -Ec '^forge-allocator-(abi|core|os) .*\|.*hardened' "$tree")" -eq 3 ;;
        alloc|full) ! grep -Eq '^forge-allocator-.*\|.*hardened' "$tree" || exit 1 ;;
        *) ! grep -Fq 'forge-allocator-' "$tree" || exit 1 ;;
    esac
}

# One fresh Cargo home with no third-party index. Reuse artifacts across the
# small programs, but give each consumer its own manifest and lockfile.
(
    export CARGO_HOME="$tmp/fresh-cargo"
    for mode in "${modes[@]}" direct-hash direct-time direct-log direct-regex; do
        select_modules "$mode"
        mkdir -p "$tmp/probe-$mode/src"
        cd "$tmp/probe-$mode"
        cp -R "$tmp/registry/.cargo" .
        sed '/^\[dependencies\]/q' "$tmp/registry/Cargo.toml" > Cargo.toml
        write_consumer "${mode#direct-}"
        if [[ "$mode" == direct-* ]]; then
            module=${mode#direct-}
            echo "forge-$module = \"=0.3.0\"" >> Cargo.toml
            sed -i "s/forge_std::$module/forge_$module/g" src/main.rs
        elif [[ "$mode" == all ]]; then
            echo 'forge-std = "=0.3.0"' >> Cargo.toml
        else
            features=$(printf '"%s", ' "${modules[@]}")
            echo "forge-std = { version = \"=0.3.0\", default-features = false, features = [$features] }" >> Cargo.toml
        fi
        cargo +1.85.0 generate-lockfile --offline
        tree="$out/packages/registry-$mode.tree"
        if [[ "$mode" == direct-* ]]; then
            cargo tree --locked --offline > "$tree"
            ! grep -Eq 'proc-macro|forge-std |forge-serde' "$tree" || exit 1
            grep -Fq "forge-$module v0.3.0" "$tree"
        else
            check_graph "$mode" "$tree"
        fi
        for toolchain in "${toolchains[@]}"; do
            echo "Registry consumer $mode on $toolchain"
            cargo +"$toolchain" run --target-dir "$tmp/clients-$toolchain" --locked --offline
        done
    done
)

# A distinct store and application per profile. No build can reuse a previous
# consumer's target directory or silently substitute another code generator.
for dir in release debug; do
    for mode in "${modes[@]}"; do
        select_modules "$mode"
        profile=(--release)
        label=$mode
        if [[ "$dir" == debug ]]; then
            profile=()
            label=dev-$mode
        fi
        export FORGE_STORE="$tmp/store-$label"
        mkdir -p "$tmp/$label/src"
        cd "$tmp/$label"
        sed '/^\[dependencies\]/,$d' "$tmp/registry/Cargo.toml" > Cargo.toml
        write_consumer "$mode"
        sha256sum Cargo.toml src/main.rs > "$tmp/before"
        echo "Store configuration $label"
        "$forge" std warm "${profile[@]}" "${modules[@]}"
        sha256sum -c "$tmp/before"
        test ! -e forge-libs
        test ! -e Cargo.lock
        test ! -e target
        "$forge" std add "${modules[@]}"
        check_graph "$mode" "$out/packages/$label.tree"
        if [[ "$mode" == alloc* ]]; then
            cargo +1.85.0 run --target-dir msrv --locked --offline
        fi
        "$forge" build "${profile[@]}" --no-llvm-fallback --offline --locked 2>&1 | tee "$out/packages/store-$label.log"
        grep -Eq "^forge: $expected units from the store( [(].*[)])?, 1 compiled( |$)" "$out/packages/store-$label.log"
        "./target/$dir/stock-consumer"
        cargo +stable run "${profile[@]}" --target-dir ordinary --locked --offline
    done
done
echo "All ${#packages[@]} packages, ${#toolchains[@]} toolchains and $((${#modes[@]} * 2)) store configurations passed."
