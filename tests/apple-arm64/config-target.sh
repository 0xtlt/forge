#!/usr/bin/env bash
# SDK-only Cargo routing and incremental deployment-target regression.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
forge=${FORGE_BIN:-"$repo/target/release/forge"}
export FORGE_BACKEND=${FORGE_BACKEND:-"$(dirname "$forge")/librustc_codegen_forge.dylib"}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

host=aarch64-apple-darwin
sim=aarch64-apple-ios-sim
export REAL_CARGO=$(rustup which --toolchain nightly cargo)
export REAL_RUSTC=$(rustup which --toolchain nightly rustc)
sysroot=$(dirname "$(dirname "$REAL_RUSTC")")
tools="$out/$(basename "$sysroot")"
mkdir -p "$tools/bin" "$out/app/host_dep" "$out/cargo-home"
ln -s "$sysroot/lib" "$tools/lib"
export FORGE_CARGO="$tools/bin/cargo" FORGE_RUSTC="$tools/bin/rustc"
export FORGE_HOME="$out/home" CARGO_HOME="$out/cargo-home"
unset CARGO_BUILD_TARGET IPHONEOS_DEPLOYMENT_TARGET SDKROOT
# Record each actual compiler command, including flags added by Forge.
cat > "$FORGE_RUSTC" <<'EOF'
#!/usr/bin/env bash
args=("$@")
while [[ $# -gt 1 ]]; do
    if [[ $1 == --crate-name && $2 =~ ^(app|build_script_build|host_dep)$ ]]; then
        printf '%s\n' "${args[@]}" > "$TRACE/$2"
        printf '%s\n' "${SDKROOT:-}" > "$TRACE/$2.sdk"
        break
    fi
    shift
done
exec "$REAL_RUSTC" "${args[@]}"
EOF
cat > "$FORGE_CARGO" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$TRACE/cargo"
exec "$REAL_CARGO" "$@"
EOF
chmod +x "$FORGE_CARGO" "$FORGE_RUSTC"
cd "$out/app"
cat > Cargo.toml <<'EOF'
[workspace]
[package]
name = "app"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "app"
path = "main.rs"
[build-dependencies]
host_dep = { path = "host_dep" }
EOF
cat > host_dep/Cargo.toml <<'EOF'
[package]
name = "host_dep"
version = "0.1.0"
edition = "2024"
[lib]
path = "lib.rs"
EOF
echo 'pub fn build() { println!("cargo::rerun-if-changed=build.rs"); }' > host_dep/lib.rs
echo 'fn main() { host_dep::build(); }' > build.rs
echo 'fn main() { println!("ok"); }' > main.rs

run_case() {
    local name=$1 expected=$2
    shift 2
    export TRACE="$out/trace-$name" CARGO_TARGET_DIR="$out/target-$name" FORGE_STORE="$out/store-$name"
    mkdir "$TRACE"
    "$forge" "$@" >"$TRACE/build.log" 2>&1 || { cat "$TRACE/build.log"; exit 1; }
    grep -Fxq -- "-Zcodegen-backend=$FORGE_BACKEND" "$TRACE/app"
    if [[ $expected == "$sim" ]]; then test -x "$CARGO_TARGET_DIR/$sim/release/app"; fi
    for crate in build_script_build host_dep; do
        test -s "$TRACE/$crate"
        if [[ $expected == "$sim" ]]; then
            if grep -Eq 'codegen-backend|^--target$' "$TRACE/$crate"; then cat "$TRACE/$crate"; exit 1; fi
        else
            grep -Fxq -- "-Zcodegen-backend=$FORGE_BACKEND" "$TRACE/$crate"
        fi
    done
    echo "$name passed"
}

build=(build --release)
mkdir .cargo
echo "[target.$sim]" > .cargo/config.toml
run_case native "$host" "${build[@]}"
test "$(wc -l < "$TRACE/cargo")" -eq 1

echo "build.target = '$sim'" > "$CARGO_HOME/config.toml"
run_case cargo-home "$sim" "${build[@]}"
mkdir ../.cargo
echo "build.target = '$host'" > ../.cargo/config.toml
run_case parent-over-home "$host" "${build[@]}"
echo "build.target = '$sim'" > .cargo/config.toml
run_case local-over-parent "$sim" "${build[@]}"
CARGO_BUILD_TARGET=$host run_case env-over-local "$host" "${build[@]}"
CARGO_BUILD_TARGET=$sim run_case explicit-host "$host" "${build[@]}" --target "$host"
CARGO_BUILD_TARGET=$host run_case explicit-cross "$sim" "${build[@]}" --target="$sim"
rm .cargo/config.toml "$CARGO_HOME/config.toml"
echo "build.target = '$sim'" > ../.cargo/config.toml
run_case inherited "$sim" "${build[@]}"
echo "build.target = '$host'" > ../.cargo/config
run_case legacy "$host" "${build[@]}"
rm ../.cargo/config.toml ../.cargo/config
CARGO_BUILD_TARGET=$sim run_case env "$sim" "${build[@]}"

echo "build.target = ['$sim']" > ../.cargo/config.toml
run_case inherited-array "$sim" "${build[@]}"
test "$(wc -l < "$TRACE/cargo")" -eq 1
echo "build.target = ['$host']" > "$CARGO_HOME/config.toml"
run_case merged-inherited-arrays "$sim" "${build[@]}"
test "$(wc -l < "$TRACE/cargo")" -eq 2
test -x "$CARGO_TARGET_DIR/$host/release/app"
rm ../.cargo/config.toml "$CARGO_HOME/config.toml"

echo "build.target = ['$sim']" > target-config.toml
run_case config-file "$sim" "${build[@]}" --config=target-config.toml
CARGO_BUILD_TARGET=$host run_case merged-array "$sim" "${build[@]}" --config target-config.toml
test -x "$CARGO_TARGET_DIR/$host/release/app"
echo 'include = ["../target-config.toml"]' > .cargo/config.toml
run_case include "$sim" "${build[@]}"
(cd .. && run_case change-dir "$sim" -Zunstable-options -C app "${build[@]}")
rm .cargo/config.toml
CARGO_TERM_COLOR=always run_case no-target-override "$host" "${build[@]}" --config 'net.offline=true'
CARGO_BUILD_TARGET=$host run_case inline "$sim" --config "build.target='$host'" "${build[@]}" --config "build.target='$sim'"

sdk=$(xcrun --sdk iphonesimulator --show-sdk-path)
mobile=("${build[@]}" --config "build.target='$sim'" --config "env.SDKROOT='$sdk'")
run_case sdk "$sim" "${mobile[@]}" --config "env.IPHONEOS_DEPLOYMENT_TARGET='17.2'"
test "$(cat "$TRACE/app.sdk")" = "$sdk"
binary="$CARGO_TARGET_DIR/$sim/release/app"
version() { xcrun vtool -show-build "$binary" | awk -v key="$1" '$1 == key {print $2}'; }
test "$(version platform)" = IOSSIMULATOR
test "$(version sdk)" = "$(xcrun --sdk iphonesimulator --show-sdk-version)"
test "$(version minos)" = 17.2
"$forge" "${mobile[@]}" --config "env.IPHONEOS_DEPLOYMENT_TARGET='18.2'"
test "$(version minos)" = 18.2
rm "$TRACE/app"
"$forge" "${mobile[@]}" --config "env.IPHONEOS_DEPLOYMENT_TARGET='18.2'"
test ! -e "$TRACE/app"
echo 'incremental deployment target passed'
