#!/usr/bin/env bash
# Keep each command's result even when a sibling command failed. Parallel
# callers use distinct labels, and only one nextest run writes XML at a time.
set -euo pipefail
name=$1
shift
dir=ci-results/$name
mkdir -p "$dir"
# Only record public switches needed to reproduce this invocation.
for key in FORGE_TOOLCHAIN FORGE_BACKEND FORGE_STABLE_TOOLCHAIN FORGE_STABLE_BACKEND \
    FORGE_EXPERIMENTAL_WINDOWS FORGE_TEST_TRIPLE FORGE_TEST_CC FORGE_TEST_CXX \
    RUSTC_BOOTSTRAP TARGET PLUGIN OPTS WASM_OPT; do
    value=${!key:-}
    if [[ -n $value ]]; then printf '%s=%q ' "$key" "$value"; fi
done > "$dir/env"
printf '%q ' "$@" > "$dir/command"
printf '%s' "$PWD" > "$dir/workspace"
junit=target/nextest/ci/junit.xml
is_nextest=false
if [[ $* == *"nextest run "* ]]; then
    is_nextest=true
    rm -f "$junit" "$dir/junit.xml"
fi

start=$SECONDS
rc=0
"$@" > "$dir/output" 2>&1 || rc=$?
if $is_nextest; then
    if [[ -s $junit ]]; then
        mv "$junit" "$dir/junit.xml"
    else
        echo "Missing nextest JUnit report" >> "$dir/output"
        rc=1
    fi
fi
printf '%s %s\n' "$rc" "$((SECONDS - start))" > "$dir/status"
echo "::group::$name (exit $rc)"
cat "$dir/output"
echo "::endgroup::"
if ((rc == 0)); then
    rm -f "$dir/output"
fi
exit "$rc"
