# Forge runtime results, November 20, cycle two

All 15 final executables matched or improved the baseline file size. The cross-platform runtime target remains open. The compiler baseline is `90eea56`. The final compiler commit is `9811f54`. Measurements below compare cargo best, baseline Forge and the final Forge build, in that order. A dash means no qualifying measurement was obtained.

## Realworld and synbench

Mac results are millions of hardware cycles measured by Darwin on the host, including translation for x86-64. Linux results are guest-process CPU milliseconds. Windows results are Linux process CPU milliseconds running the MinGW executables under Wine, including loader overhead. A second 17-round Wine measurement timed the child process with the Windows performance counter. Best / baseline / final wall times were realworld 125.74 / 134.21 / 132.89 ms and synbench 1426.88 / 1103.48 / 1023.40 ms. The physical Windows PC timed out on the single SSH attempt. Wine returned Win32 error 120 for `QueryProcessCycleTime`.

| Target | Workload | Runtime, best / baseline / final | Executable bytes, best / baseline / final |
|---|---|---:|---:|
| Mac arm64 | realworld | 37.46 / 33.30 / 33.21 | 1,564,544 / 1,676,752 / 1,676,752 |
| Mac arm64 | synbench | 1379.48 / 1027.45 / 1013.64 | 1,079,120 / 1,072,160 / 1,072,160 |
| Mac x64 (Rosetta) | realworld | 91.84 / 106.98 / 104.91 | 1,734,416 / 1,959,352 / 1,955,256 |
| Mac x64 (Rosetta) | synbench | 3234.07 / 2696.92 / 2685.96 | 1,120,600 / 1,181,440 / 1,177,344 |
| Linux arm64 | realworld | 11.04 / 11.19 / 10.56 | 1,925,240 / 2,003,440 / 2,001,728 |
| Linux arm64 | synbench | 473.66 / 375.58 / 369.92 | 1,221,072 / 1,215,848 / 1,215,848 |
| Linux x64 (translated) | realworld | 57.36 / 60.43 / 56.99 | 1,989,472 / 2,280,128 / 2,262,032 |
| Linux x64 (translated) | synbench | 683.75 / 598.78 / 576.14 | 1,212,152 / 1,300,080 / 1,279,496 |
| Windows x64 (Wine) | realworld | 139.76 / 144.52 / 150.80 | 1,762,691 / 3,322,029 / 3,320,493 |
| Windows x64 (Wine) | synbench | 1474.06 / 1085.14 / 1056.14 | 1,194,280 / 2,321,896 / 2,321,896 |

Each timed execution printed the same bytes as the LLVM reference. Realworld printed `6000 1568894 20000 true`. Synbench printed `items=3314 fns=1701 tokens_len=3416067` for the supplied `big.rs`. Enabling the final postcard pass produced byte-identical realworld and synbench executables on all five targets, so both sets of samples are included.

The harness shuffled baseline, cargo best and candidate order each round. The matched Mac and Linux blocks contain 26 rounds per workload. Linux x86-64 also has 33 additional realworld rounds and 21 additional synbench rounds. The Wine CPU comparison has 15 rounds. Linux x86-64 realworld is particularly sensitive to the host load. One block of 15 runs gave 57.55 / 61.28 / 65.80 ms. An additional block of 33 gave 57.84 / 62.02 / 56.99 ms. Linux x86-64 and Wine timings come from translated execution in Docker on the same shared arm64 Mac. Cargo best used fat LTO and one codegen unit. The arm64 reference used `target-cpu=native`. The cross-built x86 reference used `x86-64-v2`, the cycle-one setting. A physical x86 native-reference comparison is still needed.

The stock three-build `bench/cargo_vs_forge.py` run also verified stdout. Its Mac arm64 readings were realworld 36.2 / 33.5 Mcycles and synbench 1238.9 / 924.4 Mcycles (cargo best / Forge).

## Carnet

Wall times below use each scenario’s minimum median across completed processes. Linux runners used eight Tokio workers. The Mac trials included 2, 6, 8, 12 and 16 workers on the shared host. The values marked † use the grouped measurements described below. An application budget overrun still supplies valid timing data when all seven checks finish. A sync timeout or process crash supplies no complete-run timing. The French scenario names were shortened for the table. File sizes are bytes of the uninstrumented benchmark.

| Scenario | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (translated) | Windows x64 (Wine) |
|---|---:|---:|---:|---:|---:|
| Open page (ms) | 31.24 / 28.99 / 28.48 | 57.71 / 71.26 / 56.32 | 30.87 / 25.82 / 25.92 | 29.65 / 38.54 / 37.28 | — / — / — |
| Type (µs) | 4.42 / 3.62 / 3.46 | 5.38 / 6.67 / 5.67 | 2.71 / 2.83 / 2.79 | 3.38 / 3.83 / 3.79 | — / — / — |
| Sync (ms) | 9140.28 / 10291.88 / 9171.84 | 13238.81 / 14713.85 / 12092.28 | 8036.62 / 9844.72 / 6843.07 | 8851.81 / 9520.61 / 10623.42 | — / — / — |
| Compact (ms) | 44.23 / 40.73 / 39.61 | 90.64 / 60.43 / 55.32 | 18.31 / 21.47 / 19.04 | 26.43 / 27.90 / 29.00 | — / — / — |
| Open design (ms) | 70.95 / 75.08 / 69.75 | 115.23 / 128.57 / 123.87 | 52.53 / 69.49 / 48.63 | 69.02 / 72.77 / 78.37 | — / — / — |
| Import updates (ms) | 437.20 / 422.79 / 380.08 | 446.65 / 655.47 / 586.62 | 354.38 / 356.75 / 340.65 | 470.09 / 617.67 / 626.87 | — / — / — |
| Edit design (µs) | 18.58 / 17.83 / 16.42 | 30.67 / 36.33 / 33.12 | 12.46 / 13.88 / 12.08 | 17.46 / 18.83 / 20.71 | — / — / — |
| Complete runs | 7 / 7 / 7 | 2 / 2 / 3 | 4 / 5 / 3 | 5 / 5 / 5 | 0 / 0 / 0 |
| File bytes | 13,156,064 / 13,276,832 / 13,276,832 | 14,059,808 / 16,235,520 / 16,227,320 | 14,038,040 / 14,690,520 / 14,541,064 | 14,851,720 / 17,635,712 / 17,310,192 | 16,321,430 / 23,969,911 / 23,958,647 |

† A separate five-scenario run supplied this wall time. The native instrumented executable read a monotonic clock through its sampling hook. Rosetta grouped executables, where available, used the benchmark’s original wall clock.

Native Mac instruction counts came from `proc_pid_rusage` around the original measured intervals. The CPU-only run measured page open, typing and the three design scenarios together. It used the original workload and checks for each scenario. The complete-process probe also included Tokio sync and compaction. Each cell is the lowest available median in millions of instructions.

| Scenario | Retired instructions, M, best / baseline / final |
|---|---:|
| Open page | 404.008892 / 407.149956 / 406.420810 |
| Type | 0.057238 / 0.057432 / 0.056843 |
| Sync | 125458.290536 / 130441.741571 / 126607.407388 |
| Compact | 372.907583 / 385.497512 / 385.986975 |
| Open design | 770.110888 / 799.504181 / 798.410892 |
| Import updates | 5152.523013 / 5058.605125 / 5057.620983 |
| Edit design | 0.213502 / 0.207385 / 0.204554 |

For completed seven-scenario Mac instruction probes, the whole process took 134.881 Gcycles (2 complete) / 130.920 Gcycles (2 complete) / 127.151 Gcycles (2 complete). Uninstrumented whole-process results in the same order were 125.634 Gcycles (5 complete) / 127.301 Gcycles (4 complete) / 123.803 Gcycles (4 complete). The supplied run-perf harness contributed 2 / 3 / 3 complete runs to the native wall-time table. The supplied cyc.sh harness was also invoked. cyc.sh accepts partial processes and takes its instruction field from the last attempt. Its raw three-attempt minima were 127.017 / 128.463 / 126.051 Gcycles. Only the separately checked complete-process figures above support runtime comparisons.

Docker returned EPERM for hardware instruction counters on both Linux architectures. Wine faulted before emitting scenario rows for the baseline and final Forge executables and for the LLVM reference. Native results remain open. The run-perf wall clock and the process-wide instruction count include different work. Only the complete process is eligible for a whole-benchmark cycle comparison.

## Code and correctness

- The x86 backend folds either input of a comparison, emits a byte memory test for a narrow mask, and folds adjacent single-use vector loads into Win64 AVX2 operands. These rules preserve flags, operand order and memory ordering. The Win64 regex scan loop lost eight instructions in disassembly.
- The Linux glibc backend bypasses std allocator wrappers for layouts whose alignment and nonzero size select exactly the same libc call. Rust's allocator handles the remaining layouts. Both Linux x86-64 workloads got smaller. AArch64 now pairs adjacent scalar F32 loads and stores.
- A guarded counted byte-append loop becomes one bulk copy when capacity, source length and alias conditions permit it. Truncation, growth and destructive forward overlap retain the scalar path. Seven interleaved Mac runs decoding 1 KiB 100,000 times lowered instructions from 1,301.551 M to 94.960 M, with both files at 404,256 bytes. Lengths from zero through 1,048,577, truncated payloads and malformed varints matched LLVM. The interpreter also checked overlapping buffers and writes into the vector’s capacity field.
- The touched crates passed their tests, including 281 optimizer tests. All 98 release end-to-end checks passed on Rosetta and on each Linux architecture. Both Macs and Linux arm64 matched all 24 Rust fixtures at O0 and O3. Linux x86-64 matched 23 at both levels. Its reference standard library lacks `AtomicI128` and `AtomicU128`. The stock Linux comparator also needs +crc for the ARM inline-assembly fixture, which passed with that flag. Under Wine, 23 of 24 matched at both levels. The LLVM reference panicked in simd_f16_x86 while Forge printed the expected zero result. Two transient LLVM link failures passed on retry. The committed backend passed 40 Linux arm64 unwind comparisons. Linux x86-64 passed 40 unwind comparisons. A release rebuild from the committed source reproduced both native Mac workload executables byte for byte.

## Trials and remaining leads

| Trial | Observed result |
|---|---|
| Specialize one-, two- and three-byte dynamic copies | On Mac arm64 realworld fell from 177.755 to 177.250 M instructions and synbench from 4,020.083 to 4,005.262 M. Carnet grew from 13,276,832 to 13,293,344 bytes, so the specialization was removed. |
| Overlap the final scalar loads of a constant-size copy | The combined trial took 178.732 M instructions on native realworld against 177.641 M at baseline. Its uninstrumented carnet file was 13,276,720 bytes. Removed before the final benchmark. |
| Remove redundant physical register copies on x86-64 | Rosetta realworld and synbench remained at 1,955,256 and 1,177,344 bytes. The two Win64 files also stayed at 3,320,493 and 2,321,896 bytes.  In 11 interleaved Rosetta runs the unmodified / trial retired-instruction minima were realworld 475.532 / 474.035 M and synbench 11068.064 / 11084.987 M. The additional register-state tracking was left out. |

1. Profile Loro replay and KV merging inside the 1,000-update sync. The baseline and reference both timed out on Mac during this round. Measure received updates and CPU work alongside wall time.
2. Profile the remaining instruction difference in 10,000-node design open. The sampling run found `Document::apply`, the postcard node visitor, `sanitize_node` and `SsTable::get` on this path.
3. Isolate regex scan, record formatting and JSON parsing on Rosetta and physical Windows. The Windows AVX2 backedge changed shape, while Rosetta realworld still trails the cargo-best reference.

## Native Windows commands

Run from this checkout on the Mac once the PC is reachable. The two streamed archives stage the committed source and the benchmark inputs in the dedicated agent directory. `S` is the shared scratchpad from the round. The commands use the existing Windows environment script and 16 Cargo jobs.

```sh
W=path/to/win.sh
S='path/to/scratch'
T='C:\forge\c2-runtime'
"$W" run forge 'if not exist c2-runtime mkdir c2-runtime'
git archive HEAD | "$W" ssh "tar -xf - -C $T"
tar -C "$S" -cf - big.rs | "$W" ssh "tar -xf - -C $T"
"$W" run forge 'if not exist c2-runtime\carnet mkdir c2-runtime\carnet'
tar -C "$S/carnet/src" --exclude=.git --exclude=target -cf - . | "$W" ssh "tar -xf - -C $T\carnet"
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime && set CARGO_BUILD_JOBS=16&& cargo build --release --target-dir target -j 16 -p forge-tool -p rustc_codegen_forge'
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64.ps1 -Backend target\release\rustc_codegen_forge.dll -Suite All'
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime && python bench\cargo_vs_forge.py --runs 3 --work cvf --input big.rs'
```

For carnet, run both commands from the same staged source. Each uses its own target directory. The final command interleaves three runs and records the printed seven-scenario results.

```sh
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime\carnet && set CARGO_TARGET_DIR=%USERPROFILE%\agents\forge\c2-runtime\carnet-best&& set CARGO_PROFILE_BENCH_LTO=fat&& set CARGO_PROFILE_BENCH_CODEGEN_UNITS=1&& set RUSTFLAGS=-Ctarget-cpu=native&& cargo bench --no-run -j 16 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu'
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime\carnet && set CARGO_TARGET_DIR=%USERPROFILE%\agents\forge\c2-runtime\carnet-forge&& set FORGE_BACKEND=%USERPROFILE%\agents\forge\c2-runtime\target\release\rustc_codegen_forge.dll&& ..\target\release\forge.exe bench --no-run -j 16 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu'
"$W" run forge 'call forge-round-env.cmd && cd c2-runtime && gcc -O2 -municode bench\windows\measure.c -o measure.exe'
"$W" ps forge /dev/stdin <<'PS'
$root = Join-Path $PWD 'c2-runtime'
$bins = foreach ($mode in 'best','forge') {
    (Get-ChildItem "$root/carnet-$mode/x86_64-pc-windows-gnu" -Filter 'perf-*.exe' -Recurse | Select-Object -First 1).FullName
}
$env:CARGO_TARGET_DIR = "$root/carnet-results"
foreach ($round in 1..3) {
    foreach ($bin in $bins) {
        Write-Host "Round $round, $bin"
        $output = & cmd.exe /d /c ('call forge-round-env.cmd >nul && "' + $root + '\measure.exe" "' + $bin + '" 2>&1')
        $rows = @($output | Where-Object { $_ -match '^\|[^|]+\|\s*[0-9]' })
        if ($rows.Count -eq 7) { $output | Tee-Object -FilePath "$root/carnet-native.log" -Append }
        else { Write-Warning "Incomplete round from $bin"; $output }
    }
}
PS
```

For the physical baseline, repeat the staging and run commands with `git archive 90eea56` and substitute `c2-runtime-base` for `c2-runtime` throughout.
