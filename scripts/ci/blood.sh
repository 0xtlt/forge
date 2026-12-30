#!/bin/sh
# Compare the unmodified Blood v0.0.28, v0.0.26, v0.0.25 or v0.0.19 examples with the stock compiler.
# Usage: scripts/ci/blood.sh /path/to/forge /path/to/blood /path/to/skills/blood/examples
set -eu
[ "$#" -eq 3 ] || { echo "expected forge, blood, examples directory" >&2; exit 2; }
absolute() { (cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd -P)" "$(basename "$1")"); }
forge=$(absolute "$1")
blood=$(absolute "$2")
examples=$(cd "$3" && pwd -P)
"$blood" --version 2>&1 | grep -E '^blood 0\.0\.(28|26|25|19) '
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
tmp=$(cd "$tmp" && pwd -P)
export HOME="$tmp/home" XDG_CACHE_HOME="$tmp/cache" FORGE_HOME="$tmp/forge" FORGE_STORE="$tmp/store"
export FORGE_BLOOD_BIN="$blood" BLOOD_JOBS=2 FORGE_THREADS=2 BLOOD_CALLS=off
mkdir "$HOME"
export SCORES=scores.csv
compare() {
    for tool in native forge; do
        status=0
        printf 'one\ntwo\nthree\n' | "./$tool exe" > "$tool.out" 2> "$tool.err" || status=$?
        printf '%s\n' "$status" > "$tool.exit"
    done
    for part in out err exit; do cmp "native.$part" "forge.$part"; done
    test "$status" -eq "$1"
    printf '%s passed (stdout, stderr, exit %s)\n' "$name" "$status"
}
for name in hello top3 byte_keys bytes filter; do
    mkdir "$tmp/$name package"
    cd "$tmp/$name package"
    cp "$examples/$name.blood" main.blood
    ns=$(awk '/^namespace / {print $2; exit}' main.blood)
    printf 'Package { name: "sample", entry: "%s.main", ffi: Ffi {} }\n' "$ns" > package.blood
    printf 'ann,5\nbob,3\nann,4\ncy,10\ndee,1\n' > scores.csv
    "$blood" build --release -o "native exe"
    "$forge" blood --forge-mode=forge --forge-explain build --release -o "forge exe" 2>receipt || {
        cat receipt >&2
        exit 1
    }
    cat receipt >&2
    grep -Eq 'Forge (compiled|store hit).*object=[0-9a-f]{64}' receipt
    grep -q 'verified .* at Blood.*native link' receipt
    compare 0
    if [ "$name" = top3 ]; then
        printf 'ann,x\n' > scores.csv
        compare 2
        rm scores.csv
        compare 1
    fi
done
