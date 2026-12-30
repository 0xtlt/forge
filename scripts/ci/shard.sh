#!/usr/bin/env bash
# The complement catches new binaries automatically. Pack the same logical
# shards into three workers on macOS, leaving two for stable and E2E.
set -euo pipefail
hub='binary(=forge_hub)'
go='binary(=forge_go)'
swift='binary(=forge_swift)'
blood='binary(/^forge_blood/) | binary(=blood_cache)'
zig='binary(=forge_zig)'
# The Linux leaf tests run in the release job, which supplies FORGE_BACKEND.
rest="not ($hub | $go | $swift | $blood | $zig | binary(=linux_leaf_rebuild))"
failed=0
source_args=(--archive-file tests.tar.zst --extract-to . --extract-overwrite)
run() {
    scripts/ci/check.sh "$1" scripts/ci/forge.sh nextest run --profile ci --no-fail-fast \
        "${source_args[@]}" --workspace-remap "$PWD" -E "$2" "${@:3}" || failed=1
    # Packed workers only unpack once, even when the first shard is red.
    if [[ -s target/nextest/binaries-metadata.json && -s target/nextest/cargo-metadata.json ]]; then
        source_args=(--binaries-metadata target/nextest/binaries-metadata.json
            --cargo-metadata target/nextest/cargo-metadata.json --target-dir-remap "$PWD/target")
    fi
}
tool() {
    run "$1" "package(=forge-tool) & ($2)"
}
crates() {
    run "crates-$1" 'not package(=forge-tool)' --partition "count:$1/2"
}
case "$1" in
    hub) tool hub "$hub" ;;
    go) tool go "$go" ;;
    swift) tool swift "$swift" ;;
    blood) tool blood "$blood" ;;
    zig) tool zig "$zig" ;;
    rest) tool rest "$rest" ;;
    crates-1) crates 1 ;;
    crates-2) crates 2 ;;
    mac-hub) tool hub "$hub"; crates 1 ;;
    mac-go) tool go "$go"; tool blood "$blood"; crates 2 ;;
    mac-swift) tool swift "$swift"; tool zig "$zig"; tool rest "$rest" ;;
    *) echo "Unknown shard $1" >&2; exit 2 ;;
esac
exit "$failed"
