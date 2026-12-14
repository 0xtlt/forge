# Chirper on Laravel Rust

From the repository root, compare Cargo (LLVM), Forge at a baseline and Forge
at HEAD. The default baseline is the latest release tag. To compare a branch
with main, run

```sh
python3 bench/bench.py --only laravel-rust --baseline origin/main \
    --runtime-runs 6 --json chirper.json --markdown chirper.md
```

This suite uses [the Laravel benchmark at 820bd6cd](https://github.com/laravel/laravel-framework-benchmarking-2026/tree/820bd6cde24f4b7cd7d0956874f724309ea0cb3e/laravel-rust).
It is separate from the existing `laravel` build and excluded from the default
suite groups. Use `--laravel-rust-dir` to supply a local repository root, or
`--laravel-rust-ref` to fetch another revision. Use trusted sources only.
The runner builds and executes the application on the host.

All three builds use the pinned lockfile, the runner's stable toolchain and
the upstream release profile. The report includes cold, source edit and
no-op build times, fallbacks and binary sizes before and after stripping
(when `strip` is installed).

## HTTP measurements

On Linux install `taskset`, `wrk` and either Podman or Docker. Allow the
engine to pull the pinned MySQL 8.4.13 image and set CPU affinity. Without
these tools or three available physical cores, the report keeps the build
results and explains why HTTP was skipped. Linux `perf` with permission to
read `L1-icache-load-misses:u` adds server misses per completed request.

The runner uses loopback ports, a random database password and a temporary
MySQL data directory in memory. It runs the upstream migrations once for
10 authors and 200 chirps. It removes the server processes, container and
anonymous volumes on exit. The container engine can cache the image.

Each round rotates the three binaries. The app gets one core, then four if
at least six physical cores are available. MySQL and the single load generator
thread use separate cores. Each sample starts a fresh server, warms it for
2 seconds and measures 8 seconds with 16 connections per app core.

The request mix follows the upstream proportions of 50% latest feed, 20%
next page, 10% previous page and 20% detail. This is a fixed-concurrency
loopback test. It does not reproduce the cloud arrival-rate ramp.
Before timing each binary on each CPU configuration, the runner compares
parsed JSON against LLVM for the three feed URLs and all 100 detail IDs.
Response mismatches, load errors and startup failures fail the HTTP run.

Markdown shows median throughput, latency percentiles and peak server RSS.
JSON also records affinity, individual samples and error counts. Use
`--fail-on-regression` for the standard build checks and HTTP failures.
Throughput and latency are informational.
