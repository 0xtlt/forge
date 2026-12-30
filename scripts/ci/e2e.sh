#!/usr/bin/env bash
# Keep independent suites running after failures and save one result per
# optimization level. Run levels serially when a script owns one output
# directory. Suites that inspect O2 binaries after the loop must stay
# together, as must the Wasm and CodeView matrices.
set -euo pipefail
jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 3)
failed=0
scripts=()
levels=()
if [[ $TARGET == x86_64-unknown-linux-gnu ]]; then
    scripts+=(
        tests/run_x86_avx512_rndscale.sh
        tests/run_x86_avx512_p3.sh
        tests/run_x86_vpclmulqdq.sh
        tests/run_codeview_names.sh
        tests/run_x86_avx512_vbmi.sh
        tests/run_x86_cpu_extensions.sh
        tests/run_x86_ifma.sh
        tests/run_x86_cpuid_crypto.sh
        tests/run_x86_sse2_packed.sh
        tests/run_x86_avx512_fma.sh
        tests/run_x86_mulhi_avg.sh
        tests/run_inline_asm.sh
        tests/run_x86_masked.sh
        tests/run_no_builtins.sh
    )
    levels+=(
        tests/run_x86_pternlog.sh
        tests/run_x86_avx512_common.sh
        tests/run_x86_avx512_tier2.sh
        tests/run_sse_convert.sh
        tests/run_x86_sha512.sh
        tests/run_x86_sm3_sm4.sh
        tests/run_x86_sse4a.sh
        tests/run_x86_simd_phase1a.sh
        tests/run_x86_simd_p1.sh
        tests/run_x86_gfni.sh
        tests/run_x86_vnni.sh
        tests/run_x86_avx_ne_convert.sh
        tests/run_x86_avx512_bf16.sh
    )
else
    scripts+=(tests/run_neon_pairwise_abd.sh)
    # PRs compare O0 and O2 (including disassembly). The full matrix
    # retains the other optimization levels on both AArch64 runners.
    opts="0 1 2 3"
    if [[ $FULL == false ]]; then opts="0 2"; fi
    OPTS="$opts" scripts/ci/check.sh neon-structured tests/run_neon_structured.sh || failed=1
fi
if [[ $TARGET != aarch64-unknown-linux-gnu ]]; then
    levels+=(tests/run_c_variadic.sh)
fi
levels+=(
    tests/run_simd_select_mul_test.sh
    tests/run_simd_gather_scatter.sh
    tests/run_simd_transcendental.sh
)
scripts+=(
    tests/run_wasm_eh.sh
    tests/run_wasm_tail.sh
    tests/run_wasm_threads.sh
    tests/run_wasm_relaxed_simd.sh
)
# shellcheck disable=SC2016 # The child expands its own positional arguments.
{
    printf 'suite %s\n' "${scripts[@]}"
    printf 'levels %s\n' "${levels[@]}"
} | xargs -P "$jobs" -n 2 bash -c '
    name=${2##*/}
    if [[ $1 == suite ]]; then
        scripts/ci/check.sh "$name" "$2" || exit 1
    else
        rc=0
        for opt in 0 1 2 3; do
            OPTS=$opt scripts/ci/check.sh "$name-O$opt" "$2" || rc=1
        done
        exit "$rc"
    fi
' _ || failed=1
JOBS="$jobs" scripts/ci/check.sh wasm tests/run_wasm.sh || failed=1
scripts/ci/check.sh lto sh tests/run_forge_lto_cli.sh "$PLUGIN" || failed=1
if [[ $RUNNER_OS == Linux ]]; then
    scripts/ci/check.sh lazy sh tests/run_forge_lazy_libs.sh "$PWD/target/release/forge" "$PLUGIN" || failed=1
fi
exit "$failed"
