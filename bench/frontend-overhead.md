# Frontend elapsed time versus CPU work

The reported 22% frontend penalty is not established as extra CPU work.
The controls reveal large scheduling noise and a mismatch between fixed-time
windows. No backend or wrapper implementation change is justified by these
measurements. This investigation corrects the interpretation of the timing
data; it does not claim a compiler speedup.

Measured on 2026-11-25, starting at commit `3959c16`, on a 14-core Apple
Silicon Mac. The external workload is not included in this repository.
It contains 606 Cargo timing units, including 552 wrapper compilations and
475 units with a frontend timing section. Its release profile uses thin LTO
and four codegen units.

## Results

Each row is one complete cold build. Frontend is the sum over the same 475
units; all 606 unit identities were checked across every run. CPU and wall
are seconds; Gcycles and Ginstructions are billions of rustc cycles and
instructions. Run numbers are within each configuration.

| Configuration | Run | Frontend s | CPU s | Wall s | Gcycles | Ginstructions |
|---|---:|---:|---:|---:|---:|---:|
| Forge, 4 threads | 1 | 289.60 | 413.64 | 61.28 | 1197.75 | 2952.10 |
| Forge, 4 threads | 2 | 435.93 | 415.82 | 82.90 | 1221.57 | 2949.75 |
| Forge + LLVM, 4 threads | 1 | 287.37 | 1080.44 | 168.13 | 3304.03 | 8099.48 |
| Forge + LLVM, 4 threads | 2 | 489.02 | 1084.03 | 189.11 | 3335.81 | 8086.93 |
| Cargo nightly | 1 | 307.95 | 1061.31 | 173.92 | 3270.21 | 8073.62 |
| Cargo nightly | 2 | 322.95 | 1028.69 | 197.46 | 3235.54 | 8065.73 |
| Cargo stable 1.99.1 | 1 | 433.28 | 1091.56 | 254.75 | 3346.96 | 8125.28 |
| Cargo stable 1.99.1 | 2 | 304.20 | 972.70 | 126.82 | 3070.98 | 8108.68 |
| Forge, 1 thread | 1 | 452.99 | 423.46 | 87.19 | 1216.93 | 2933.03 |
| Forge, 1 thread | 2 | 484.51 | 406.49 | 96.19 | 1153.89 | 2923.19 |
| Forge + LLVM, 1 thread | 1 | 461.35 | 1062.95 | 221.60 | 3277.45 | 8069.66 |
| Forge + LLVM, 1 thread | 2 | 463.32 | 1081.34 | 275.33 | 3295.51 | 8070.10 |

For the first-pass 30-second comparison, matching all three configurations
leaves 460 common units: Forge 260.76 s, wrapper + LLVM 241.52 s, and
Cargo nightly 258.96 s. Forge versus Cargo is +0.7%, not +22%. This is
still elapsed time under load, not an isolated frontend CPU measurement.

The second pass has 422 common early units: Forge 317.91 s, wrapper + LLVM
307.11 s, and Cargo nightly 192.61 s. The changing elapsed ratios are not
evidence of a stable backend penalty.

## Findings and decision

For **the same wrapper + LLVM configuration**, the second run's frontend
sum rises from 287.37 to 489.02 s (+70.2%), while CPU rises only 0.33%,
cycles 0.96%, and instructions fall 0.15%. The elapsed frontend variation
is much larger than the suspected regression, without corresponding extra
compiler work. A faster backend also changes how much frontend work fits
within the first 30 seconds.

Using the arithmetic mean of both runs, wrapper + LLVM at four threads
retires 0.29% more instructions than Cargo nightly and uses 2.06% more
rustc cycles. With one thread, its instruction count differs from Cargo
by just 0.003% and its cycles by 1.03%. Total CPU, which also includes
wrapper/store work, differs by 3.56% and 2.60%, respectively. These loaded
measurements do not establish a 22% CPU penalty in the wrapper or flags.

For Forge, four versus one frontend thread retires 0.78% more instructions
and uses 2.05% more cycles; mean total CPU is effectively unchanged
(414.73 versus 414.98 s). Mean wall time is 72.09 versus 91.69 s, but the
different background load prevents treating that as a controlled speedup.
Disabling frontend parallelism does not demonstrate a useful build-time
improvement here. Keep the existing default and the `FORGE_THREADS=1`
override. No MIR or metadata flag needs removal.

Nightly retires about 0.6% fewer instructions than stable across complete
builds. That does not isolate frontend work, and the stable stripping
warning further limits attribution. There is no evidence here for blaming
a 22% frontend CPU regression on the nightly either.

There is **no implementation before/after speedup to report**: the tables
compare existing configurations. Small frontend-specific CPU differences
remain unresolved because hardware counters cover complete rustc processes,
not individual phases. A quiet machine or phase-specific profiling would
be needed to quantify those; removing optimization-related flags on this
evidence would be speculative.

## Method

Each build used `--release --locked --timings`, a new target directory, and
an empty Forge store. Only one workload target directory existed alongside
the compiler's build directory. Targets and stores were removed after each
run. Forge reported zero store hits and 552 compilations on each successful
run. The workload's sources and configuration were not modified.

The nightly was `1.102.0-nightly (8eb778d04 2026-11-12)`, LLVM 23.1.5.
The optional stable control was `1.99.1 (58cf8f9c3 2026-10-13)`, LLVM 23.1.1.
The six configurations were run twice, reversing their order for the second
pass. Four threads is Forge's existing default; `FORGE_THREADS=1` leaves
rustc's single-thread default in place.

After waiting for competing builds to finish without obtaining a quiet
interval, the requested comparison changed to CPU cycles under the existing
load. These are **not quiet-machine wall-time benchmarks**. Recorded one-minute load
averages repeatedly exceeded 30 and reached approximately 145 at a run boundary.

`/usr/bin/time -l -p` around the build records elapsed time and cumulative
user plus system CPU time, including descendants. Its hardware counters,
however, do not aggregate the whole process tree. A separate timing launcher
around each actual rustc invocation records cycles and retired instructions;
those counters are summed. The same launcher is used in all six configurations.
It also captures compiler probes. Hardware totals exclude separate linkers,
build-script executables, Cargo, and Forge's wrapper; global CPU time includes
them. These are **whole-rustc counters, not frontend-only counters**.

The timing launcher is a script named `rustc` (Forge's wrapper dispatch
recognizes that basename):

```sh
#!/bin/sh
exec /usr/bin/time -l -p -o "$COUNTER_DIR/$$.txt" "$REAL_RUSTC" "$@"
```

`REAL_RUSTC` names the actual compiler in the selected toolchain;
`COUNTER_DIR` is a separate empty directory per run. Cargo controls set
`RUSTC` to the launcher. Forge controls set `FORGE_CARGO` to the real
nightly Cargo and `FORGE_RUSTC` to the same launcher. These launchers add
process startup overhead consistently across configurations. The backend
was built once with `cargo +nightly build --workspace --release --locked
--target-dir target-plugin` and selected explicitly with `FORGE_BACKEND`.

Frontend sums come from the `frontend` sections in Cargo's `UNIT_DATA`.
They are elapsed intervals up to the metadata notification, including
descheduling and wrapper work. They cannot be treated as CPU seconds or
divided by the number of cores to predict wall time. Comparing a fixed
30-second window also changes the set of units being measured. Match Cargo
unit indices and verify their package, version, target, mode and features;
package names alone merge distinct host and target compilations.

The stable toolchain completed with warnings that its `rust-objcopy` could
not load `libLLVM.dylib`. Its complete-build comparison is therefore less
controlled than the nightly comparisons; the toolchain installation was
left untouched.

## Source audit

In the 2026-11-25 measurements at `3959c16`, the wrapper added `-Zthreads=4`,
backend selection, path remapping and macOS linker settings. It left
`always-encode-mir`, `share-generics`, `inline-mir`, `mir-opt-level`, metadata
emission and debuginfo unchanged. The workload's profile supplied the LTO
and codegen-unit settings.

The measurements above predate the generic sharing experiment described
[below](#generic-sharing-and-runtime).

In this nightly, `rustc_interface::passes` calls
`rustc_metadata::fs::encode_and_write_metadata` before entering
`CodegenBackend::codegen_crate`. The metadata writer sends the artifact
notification before returning. Forge's `lower_ahead` and `join_codegen`
therefore cannot directly postpone that notification.

The wrapper streams rustc stderr to Cargo. On the metadata notification it
hashes the metadata and writes its content identity before forwarding the
line, so dependents can safely use the store. Dependency hashing happens
before rustc starts; output ingestion happens after rustc exits. The wrapper
does not acquire additional jobserver tokens itself. None of these facts
exclude indirect scheduling or memory contention between compiler phases.

## Validation

The workspace release build passed. All 57 `forge-tool` tests passed with
`cargo +nightly test -p forge-tool --release --locked --target-dir target-plugin`.
That investigation used the unmodified compiler and wrapper.

## Generic sharing and runtime

At `af76e738`, Forge requested generic sharing for optimized whole-program
LTO builds. It also lowered the MIR optimization level for some nightly
x86-64 Linux builds with unwinding. An explicit `-Zshare-generics=no`
suppressed both changes. To isolate them, we varied the two flags
independently on the same eligible units.

These are medians of 51 interleaved runs pinned to one core of a Ryzen 7
2700X on x86-64 Linux with nightly-2026-11-13. We used the repository's
Synbench input and Realworld workload at `af76e738`. Both release fixtures
use `panic = "abort"`, so the second row reproduces the previous default.
We counted `malloc` calls separately from timing.

| Injected flags | Synbench (ms) | Synbench malloc calls | Realworld (ms) |
|---|---:|---:|---:|
| Neither | 46.05 | 349,736 | 23.13 |
| `-Zshare-generics=yes` | 57.65 | 587,868 | 24.08 |
| `-Zmir-opt-level=1` | 46.88 | 352,438 | 23.12 |
| Both | 58.79 | 587,868 | 24.96 |

With sharing, `syn` imports the `Box<str>` clone from `proc_macro2` and
`[u8]::starts_with` from the prebuilt sysroot. In `peek_keyword` the early
inliner cannot see the copy and the optimizer cannot prove that the source
stays unchanged through the prefix check. That path accounts for 213,856
extra allocations. Underscore lookahead adds 2,702. Disabling `heapfwd`
without sharing brings back exactly those 216,558 allocations. Literal
parse errors account for another 10,767 pairs of allocations. The last 40
come from expression and lifetime lookahead.

Realworld makes nearly the same number of allocations either way. With
sharing, 81,181 of them pass through a prebuilt
`RawVecInner::try_allocate_in`. The whole-program inliner cannot see this
body in the `.forge-lto` files. In a separate experiment, excluding
prebuilt sysroot instances brought Realworld from 24.27 to 23.04 ms but
left all 587,868 Synbench allocations in place.

Forge now leaves the MIR optimization level to rustc. Eligible whole-program
LTO builds still request sharing at `s` and `z`. At `2` and `3`, the wrapper
only requests it with [`FORGE_EXPERIMENTAL_SHARE_GENERICS=1`](../docs/cli.md#sharing-generic-instantiations).
Explicit `-Zshare-generics` settings take precedence.
