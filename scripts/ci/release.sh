#!/usr/bin/env bash
# The integration tests cause Cargo to build target/release/forge and
# nextest includes it at the exact path compiled into CARGO_BIN_EXE_forge.
set -euo pipefail
tests=(
    edit_loop_fingerprint inline_llvm_fallback forge_time
    incremental_config_invalidation pgo_host_code worktree_seed
    zero_config_macro_caching cache_doctor forge_allocator stable_frontend_threads
)
if [[ ${RUNNER_OS:-} == Linux ]]; then tests+=(linux_leaf_rebuild); fi
args=()
for test in "${tests[@]}"; do args+=(--test "$test"); done
scripts/ci/forge.sh nextest archive --locked --release --archive-file release.tar.zst \
    -p rustc_codegen_forge --lib -p forge-tool "${args[@]}"
test -x target/release/forge
