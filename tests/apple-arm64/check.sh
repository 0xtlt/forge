#!/usr/bin/env bash
# SDK-only checks. Run after building the release plugin and forge-tool.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
bin=${FORGE_BIN_DIR:-"$src/../../target/release"}
bin=$(cd "$bin" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
check_version() {
    local load
    load=$(xcrun vtool -show-build "$1")
    [[ $(awk '$1 == "platform" {print $2}' <<<"$load") == "$platform" ]]
    [[ $(awk '$1 == "minos" {print $2}' <<<"$load") == "$2" ]]
    [[ $(awk '$1 == "sdk" {print $2}' <<<"$load") == "$3" ]]
}
# Keep the test's Cargo artifacts, shared store and CLI configuration local.
export CARGO_TARGET_DIR="$out/target" FORGE_HOME="$out/home" FORGE_STORE="$out/store"
export FORGE_BACKEND="$bin/librustc_codegen_forge.dylib"
unset FORGE_AARCH64_LSE SDKROOT
mkdir -p "$out/app/src"
cat > "$out/app/Cargo.toml" <<'TOML'
[package]
name = "apple_probe"
version = "0.1.0"
edition = "2024"
TOML
echo 'fn main() { println!("cargo::rerun-if-changed=build.rs"); }' > "$out/app/build.rs"
cat > "$out/app/src/main.rs" <<'RS'
#[cfg(target_abi = "macabi")]
#[link(name = "UIKit", kind = "framework")]
unsafe extern "C" {
    static UIContentSizeCategoryLarge: *const core::ffi::c_void;
}

fn main() {
    #[cfg(target_abi = "macabi")]
    assert!(!unsafe { UIContentSizeCategoryLarge }.is_null());
    println!("{}", std::env::consts::OS);
}
RS
"$bin/forge" gen "$out/sample.fir" 1
while read -r name llvm sdk deployment version floor platform atomic; do
    target=aarch64-apple-$name
    mkdir "$out/$name"
    cd "$out/$name"
    env "$deployment=$version" rustc +nightly --target "$target" -O --crate-type rlib \
        "-Zcodegen-backend=$bin/librustc_codegen_forge.dylib" "$src/abi.rs" -o libabi.rlib
    ar -x libabi.rlib
    for obj in *.rcgu.o *.asm.o; do check_version "$obj" "$version" "n/a"; done
    "$bin/forge" compile "$out/sample.fir" --target="$target" -o ir.o
    check_version ir.o "$floor" "n/a"
    xcrun llvm-objdump --mattr=+lse -dr ./*.rcgu.o > disassembly
    grep -wq "$atomic" disassembly
    xcrun --sdk "$sdk" clang -target "arm64-apple-$llvm" -Wl,-fatal_warnings \
        "$src/main.c" ./*.rcgu.o ./*.asm.o -o abi-smoke
    if [[ $platform == MACCATALYST ]]; then
        sdk_version=$(xcodebuild -version -sdk macosx iOSSupportVersion)
    else
        sdk_version=$(xcrun --sdk "$sdk" --show-sdk-version)
    fi
    check_version abi-smoke "$version" "$sdk_version"
    xcrun otool -L abi-smoke | grep -Fq '/usr/lib/libSystem.B.dylib'
    # A panic in the host build script would expose accidental Forge routing.
    env "$deployment=$version" FORGE_TIME=1 FORGE_TEST_PANIC=build_script_build \
        "$bin/forge" build --release --target "$target" --manifest-path "$out/app/Cargo.toml" >cargo.log 2>&1 || { cat cargo.log; exit 1; }
    grep -Eq 'cgu apple_probe.*MIR->IR' cargo.log
    if grep -Eq 'Forge backend panicked|using LLVM for' cargo.log; then cat cargo.log; exit 1; fi
    app="$CARGO_TARGET_DIR/$target/release/apple_probe"
    check_version "$app" "$version" "$sdk_version"
    if [[ $platform == MACCATALYST ]]; then
        xcrun otool -L "$app" | grep -Fq '/System/iOSSupport/System/Library/Frameworks/UIKit.framework/'
    fi
    echo "$target passed ($platform $version)"
done <<'TARGETS'
ios ios17.2 iphoneos IPHONEOS_DEPLOYMENT_TARGET 17.2 10.0 IOS ldxr
ios-sim ios17.2-simulator iphonesimulator IPHONEOS_DEPLOYMENT_TARGET 17.2 14.0 IOSSIMULATOR ldadd
ios-macabi ios17.2-macabi macosx IPHONEOS_DEPLOYMENT_TARGET 17.2 14.0 MACCATALYST ldadd
tvos tvos17.2 appletvos TVOS_DEPLOYMENT_TARGET 17.2 10.0 TVOS ldxr
tvos-sim tvos17.2-simulator appletvsimulator TVOS_DEPLOYMENT_TARGET 17.2 14.0 TVOSSIMULATOR ldadd
visionos xros2.2 xros XROS_DEPLOYMENT_TARGET 2.2 1.0 VISIONOS ldadd
visionos-sim xros2.2-simulator xrsimulator XROS_DEPLOYMENT_TARGET 2.2 1.0 VISIONOSSIMULATOR ldadd
watchos watchos26.1 watchos WATCHOS_DEPLOYMENT_TARGET 26.1 26.0 WATCHOS ldxr
watchos-sim watchos10.2-simulator watchsimulator WATCHOS_DEPLOYMENT_TARGET 10.2 7.0 WATCHOSSIMULATOR ldadd
TARGETS
