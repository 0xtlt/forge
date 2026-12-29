# The Forge allocator

`forge-alloc` is a general memory allocator in Rust, without dependencies and without `std`. One engine serves Rust programs, C programs, and later the code that Forge generates for other languages.

| Crate | Contents |
|---|---|
| [`forge-alloc-core`](../crates/forge-alloc-core) | The engine: size classes, pages, thread heaps, depots, large blocks, return of memory. It reaches the operating system only through the traits of `os.rs` |
| [`forge-alloc-os`](../crates/forge-alloc-os) | Those traits for Linux, macOS and Windows, and the state of each thread |
| [`forge-alloc-abi`](../crates/forge-alloc-abi) | `ForgeAlloc` for `#[global_allocator]`, the private `__forge_v1_*` functions, and the C interface `fa_v1_*` of [`forge_alloc.h`](../crates/forge-alloc-abi/include/forge_alloc.h) |

Nothing uses it by default (`--allocator=system`). Opt in for eligible final executables on Linux (`x86_64`/`aarch64`, `musl` and `gnu`), macOS (ARM64 and x64) and experimental Windows x64 (GNU and MSVC, with `FORGE_EXPERIMENTAL_WINDOWS=1`) with `forge build --release --allocator=forge` (fast profile) or `forge build --release --allocator=forge-hardened` (hardened profile), or via `FORGE_ALLOCATOR=forge` / `FORGE_ALLOCATOR=forge-hardened`.

On Windows x64, linking and execution have been verified with GNU/MinGW.
MSVC object files have been checked for TLS and relocations. Linking and
running the allocator with the MSVC runtime remain untested.

On Linux, the allocator uses initial-exec TLS to avoid calling
`__tls_get_addr` during allocation. On musl, link a shared library that
uses `ForgeAlloc` at process startup. Loading such a `cdylib` later with
`dlopen` can fail with `initial-exec TLS resolves to dynamic definition`.

When no prebuilt archive is installed under `$FORGE_HOME/allocator/<target>/` or supplied via `FORGE_ALLOC_ARCHIVE`, `--allocator=forge` and `--allocator=forge-hardened` build and cache separate runtime archives from the Forge workspace sources (`crates/forge-alloc-*`).

For direct `rustc -Zcodegen-backend=...` invocations outside `forge-tool`, set `FORGE_ALLOCATOR=forge` and pass `-Lnative=<dir> -lstatic=forge_alloc_<hash>` (built from `forge-alloc-abi` with `--features private-shims,panic-abort`, without `--whole-archive`), or set `FORGE_ALLOCATOR=forge-hardened` and pass `-Lnative=<dir> -lstatic=forge_alloc_hardened_<hash>` (built with `--features private-shims,panic-abort,hardened`). Fast and hardened profiles publish distinct link-time layout sentinels (`__forge_v1_layout_<id>`) so mismatched archives fail to link. Kill switches: `FORGE_NO_ALLOC_REDIRECT=1` keeps calls going through the `__rust_alloc` shim, and `FORGE_NO_ALLOC_FAST_PATH=1` disables static size-class lowering (`__forge_v1_alloc_class`, `__forge_v1_alloc_zeroed_class`, `__forge_v1_free_class`, `__forge_v1_realloc_class`, and same-class `realloc` elision). In `forge-hardened` mode, static size-class lowering and same-class `realloc` elision are always disabled so every allocation, resize, and free goes through full hardened validation.

## Use

The allocator crates build on stable Rust. The compiler backend still uses the repository’s pinned nightly.

```rust
use forge_alloc_abi::ForgeAlloc;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();
```

C, with a static library that has no dependencies besides the C library:

```sh
cargo rustc -p forge-alloc-abi --lib --crate-type staticlib --features staticlib --release \
  --config "profile.release.panic='abort'" --config "profile.release.lto='fat'"
```

`private-shims` and `c-sdk` export one of the two sets of symbols alone. `malloc` and `free` are never replaced, and the two families must not be mixed.

### Zig

[`forge_alloc.zig`](../crates/forge-alloc-abi/include/forge_alloc.zig) provides
a `std.mem.Allocator` for Zig 0.16 and 0.17. In [Hub](hub.md#allocator-selection),
enable `zig_allocator = true` and use `@import("root").forge_alloc.allocator()`.

#### Outside Hub

From the repository root on Linux or macOS, build the Zig archive and run
the [standalone example](../crates/forge-alloc-abi/tests/sdk.zig). It grows
an allocation, checks its contents and prints the allocator layout ID.

```sh
sh crates/forge-alloc-abi/zig-sdk.sh standard
cp crates/forge-alloc-abi/include/forge_alloc.zig crates/forge-alloc-abi/tests/sdk.zig target/release/
cd target/release
zig build-exe sdk.zig libforge_alloc.a -lc
./sdk
```

Replace `standard` with `hardened` for the hardened profile. If you set
`CARGO_TARGET_DIR`, use that directory in place of `target`. In your own
project, put `forge_alloc.zig` beside your source and call
`@import("forge_alloc.zig").allocator()`.

Use `libforge_alloc.a` for Zig. The script packages the allocator as a single
object so Zig supplies its own compiler runtime. The C archive also bundles
Rust's compiler builtins. On Linux arm64 the linker can pick up Rust's
`__divti3` from that archive and require `rust_eh_personality` even with
aborting panics.

The allocator borrows the linked image's default domain. Keep that image
loaded until all blocks are freed. Zero-length allocations follow Zig's
empty-slice rules. Resize stays in place. Remap may move without copying
and leaves the old slice valid on failure, so Zig can allocate and copy
during `realloc`. Free the last successful slice with its original alignment,
including when freeing on another thread.

## How it works

**Size classes.** 80 classes up to 32 KiB: steps of 8 bytes up to 128, then 8 classes for each doubling, so a block is at most 12.5% larger than its request there. Alignments up to 4096 round the size up, and the class then has the alignment. The class comes from a few instructions without a table, and from none when the size is a constant. Larger requests get a reservation of their own.

**Pages.** A page holds blocks of one class: 64 KiB, or 256 KiB for classes above 4 KiB. A sparse 4 MiB segment holds 63 data grains and a 64 KiB directory grain. The directory uses 32 KiB of grain 0. The OS page size determines how the remaining space protects it.
- **4 KiB and 16 KiB pages** (Linux, Windows, macOS): bilateral guards place the 32 KiB directory at `[16 KiB, 48 KiB)`, flanked by a 16 KiB leading guard `[0, 16 KiB)` and a 16 KiB trailing guard `[48 KiB, 64 KiB)`. Both flanks are marked inaccessible (`PROT_NONE` on Unix; left uncommitted `PAGE_NOACCESS` on Windows, where only `[16 KiB, 48 KiB)` is committed), protecting the segment header from forward overflows out of grain 63 of an adjacent lower segment and protecting descriptors from backward underflows out of grain 1.
- **32 KiB pages**: directory at `[0, 32 KiB)` with a 32 KiB trailing guard at `[32 KiB, 64 KiB)`.
- **64 KiB pages and larger**: no guard fits inside grain 0, so guard protection is skipped.

On Linux x86-64 the standard profile can also place small pages in dense segments. Each has a separate 64 KiB directory grain followed by 32 data grains aligned as a single 2 MiB run. The run follows the system transparent huge page (THP) policy. The hardened profile uses sparse segments.

With four virtual memory areas per guarded segment and a Linux `vm.max_map_count` of 65,530, about 16,000 segments fit before accounting for other mappings. That represents roughly 64 GiB of sparse segments or 32 GiB of dense payload. Other mappings reduce both estimates.

Medium pages grow down from the high end of a sparse segment. With THP set to `always`, one small write there can fault in the entire upper 2 MiB. Forge requests `MADV_NOHUGEPAGE` for sparse segments before installing the guards. If the kernel declines the hint, the segment keeps the system policy. Direct reservations retain their existing policy.

The line that the owner writes and the line that other threads write are separate. New blocks are handed out in batches, so untouched memory stays untouched.

**Compiler fast paths.** When `--allocator=forge` is active without `FORGE_NO_ALLOC_FAST_PATH=1`, post-optimization lowering specializes constant small-class calls directly to `__forge_v1_alloc_class`, `__forge_v1_alloc_zeroed_class` (preserving the page zeroed flag so fresh OS-zeroed pages are not re-zeroed), `__forge_v1_free_class`, and `__forge_v1_realloc_class` for constant small-class growths (`new_class > old_class`, safe even after in-place shrinks because `free_class` falls back to the radix map when a block resides in another page). Constant small-class `realloc` calls whose old and new layouts map to the same small class (outside `Invoke`) are elided directly to their input pointer; constant shrinks (`new_class < old_class`) stay on generic `__forge_v1_realloc` so in-place shrinking (`new > capacity/2`) and OOM-safe fallback are preserved. Under `--allocator=forge-hardened`, these class bypasses and same-class `realloc` elisions are disabled while direct `__forge_v1_*` shim redirection remains active.

**Hardening and diagnostics.** Domain startup records explicit entropy quality (`EntropyQuality::Os` vs `EntropyQuality::WeakFallback`) in a zero-initialized atomic so the static `Domain` remains in `.bss`, queryable via `Domain::entropy_quality`, `ForgeAlloc::entropy_quality`, `Stats::entropy_quality`, and `fa_v1_entropy_quality`. On Linux, `getrandom(GRND_NONBLOCK)` returning `EAGAIN` (unseeded kernel CSPRNG pool) falls back to `/dev/urandom` for best-effort bytes while reporting `WeakFallback`; `ENOSYS` or `EPERM` (older kernel or seccomp) reading `/dev/urandom` still reports `Os`. Local free-list links are encoded with the per-page secret coupled to the slot address (`next ^ key ^ (slot_addr >> 3)`), and local frees check for immediate double-frees (`block == head`) and trap via `fatal()`.

**Hardened profile (`--allocator=forge-hardened`).** Built from the same `forge-alloc` engine with the compile-time Cargo feature `hardened` so `--allocator=forge` carries zero extra branches, zero extra struct fields, and zero runtime overhead from hardened checks, while `Domain::new()` remains 100% all-zero bytes in `.bss` in both profiles. When `--allocator=forge-hardened` is selected:
- **Out-of-band atomic per-page occupation bitmap and atomic large-block claims**: each active page gets an off-page `AtomicU64` bitmap from `Arena` (never inline in user blocks and never expanding the 512-byte `PageDesc` slot). Allocations atomically set bit `0 -> 1` (aborting via `fatal()` if already set). Local, sized, and remote frees validate exact slot boundary alignment (aborting immediately on interior pointers such as `p + 1`) and atomically clear bit `1 -> 0` before any quarantine or remote-list push (deterministically catching immediate, delayed, and concurrent cross-thread double-frees). Local free-list pops and remote drains also validate link bounds and slot alignment before dereferencing. Large-block frees validate page alignment and atomically claim the radix entry with a compare-and-exchange (`Large(desc) -> 0`) before touching or scrubbing the block, aborting via `fatal()` on concurrent or repeated double-free; large-block queries and resizes also require an exact base-pointer match.
- **8-byte secret tail canary with one-way PRF derivation**: every small and medium slot reserves its final 8 bytes for a per-page, per-slot secret 64-bit canary (`usable_stride = stride - 8`, preserving exact alignment up to 4096 bytes with no leading header; requests with `n + 8 > 32 KiB` move to direct large reservations). Domain startup fetches a second independent 64-bit OS entropy secret dedicated to canaries, and derives per-page keys and per-slot canaries via a non-invertible SipHash-2-4 PRF so a leaked canary or free-list key cannot recover domain secrets or neighboring slot canaries. The canary is written on allocation and verified before modification or reuse on `free`, `free_sized`, `realloc`, `realloc_class`, `resize_in_place`, and `remap`, aborting immediately via `fatal()` on mismatch.
- **Payload scrubbing without sparse page faulting**: `free` zeroes the entire slot (payload and canary) for small/medium blocks before quarantine, `pop_local` clears the free-list link word, bump allocations from non-zeroed recycled or weakly-purged pages scrub `[0..usable_stride)` before returning, and in-place small/medium shrinks scrub the released tail bytes while keeping the canary intact. Large blocks are scrubbed when retained in `Spare` (and on in-place shrink for only the retained tail bytes inside the last kept OS page), whereas large blocks exceeding the spare cap go straight to `OsVm::release` without scrubbing so untouched sparse pages are never faulted in before unmapping.
- **16-shard bounded FIFO quarantine**: freed small/medium blocks wait in a 16-shard FIFO quarantine ring capped at 1 MiB total across the domain (64 KiB per shard on 16-shard domains) before returning to page free lists, delaying reuse after free while keeping page accounting and `audit` exact. The quarantine drains cleanly on thread exit (`release_heap`), `collect_thread`, `collect_domain`, and OOM pressure (`relieve`) before retrying.
- **Bilateral guard pages on large/direct reservations**: every direct/large reservation is flanked by a leading `PROT_NONE` guard region and a trailing `PROT_NONE` guard page (`PAGE_NOACCESS` on Windows), preserving `errno`, honoring alignments above the OS page size, keeping in-place shrink (`resize_in_place`) tightly guarded, and replacing `mremap` moves with alloc+copy+scrub+free. On Linux, these bilateral guards add ~2 additional VMAs per large block (3 VMAs per isolated large reservation), capping live large blocks at ~32,000 (~1 GiB of minimum-size large blocks) under the default `vm.max_map_count = 65530` unless `vm.max_map_count` is raised.
- **Strict OS entropy**: domain startup aborts via `fatal()` if OS cryptographic entropy fails (`EntropyQuality::WeakFallback`) for either domain secret instead of continuing with weak local mixing.
- **Limits of hardened mode**: the 8-byte tail canary adds class rounding overhead on small allocations (for example, an 8-byte request uses a 16-byte slot), tail canaries detect overflows at `free`/`realloc` rather than on the overflowing store itself, large-block internal slack (up to the OS page boundary and up to 25% slack when reusing a cached block from `Spare`) is not canary-guarded inside the allocation (overflows past the reserved payload hit the trailing guard page instead), the 16-shard FIFO quarantine (1 MiB domain total, 64 KiB per shard) delays reuse within its budget rather than permanently retiring virtual addresses, and scrubbing plus bilateral guards increase CPU and VMA usage relative to `--allocator=forge`.
  - Large blocks have no quarantine: once a freed large block is reused from `Spare` at the same address, a later stale `free` targets the new owner's block (concurrent double-free before reuse is caught by the atomic radix CAS).
  - A `free` racing an in-place large `realloc` is not caught by the radix CAS (moving `realloc` is covered).

**Threads.** A thread keeps at most 56 pages, including up to eight medium pages, for a combined span of at most 5 MiB. In the standard profile, classes with 16 to 56 blocks per small page can keep two additional full pages inside this budget after a local return. The next miss checks these pages for returns before going to a depot. All attached pages participate in the same eviction clock. Only the pages and slots a thread uses need to be touched. Pages above those limits go to shared depots sorted by class and by at most 16 shards.

On x86-64 Linux the standard profile checks the number of attached heaps when adding a page. With at least eight heaps the clock initially allows five pages per heap, at most one of them medium. This limits the span to 512 KiB per worker. Existing heaps adjust on the next attachment. Each heap counts page attachments under this smaller budget and discounts 32 for every 64 frees, down to zero. At 1,024 excess attachments it restores the full budget for the rest of that heap's lifetime. This keeps workers that repeatedly change size classes from continually exchanging pages through the depots.

Keeping these pages avoids churn across size classes, but an idle worker can retain its active pages indefinitely. `collect_domain(true)` cannot reclaim them. A worker can call `collect_thread(true)` before parking to give them up.

In the standard profile, allocation and free inside an owned page need no atomic operation. A non-owner publishes a return with a release OR into a separate bitmap. Each standard return bitmap starts on a 128-byte boundary so writers to different pages do not share a cache line. The owner acquires up to 64 returns at a time and can serve consecutive slots directly from the page. If more than 64 slots remain outstanding at handoff, a single drain cannot empty the page. The next owner or depot collection can claim the pending returns. Each one stays charged to the page until then. The hardened profile keeps its separate live-slot bitmap, FIFO quarantine and checked remote stack.

**Finding a block.** The standard Rust allocator uses the supplied layout to find the current page and any other attached pages of its class. If none contains the block, a four-level tree covering 48 bits identifies the allocation. A thread can reuse a permanent leaf but must reload its entry on every lookup. Retiring a large block clears that entry. While the reservation stays at the same address, the retired descriptor can keep the slot address for publication on reuse. A fresh piece goes through the tree on first use.

**Returning memory.** Empty pages normally wait for reuse up to 1/32 of the recent peak, clamped to 512 KiB through 16 MiB. If a purged page is needed again within 100 ms, empty pages can temporarily borrow from the unused 4 MiB spare allowance. The delay starts at 32 ms and adapts between 0 and 250 ms. Every 64 frees through the address map or the standard sized local path, a thread also checks for maintenance. At most once per 8 ms it samples one active page and gives it up if unchanged and empty. One worker per domain and millisecond can sweep expired memory. It skips busy queues and strongly purges at most two small pages or one medium page, plus at most one large block. There is no background thread. A program that stops allocating can call `collect_thread(true)` on its threads and `collect_domain(true)` to return unused memory immediately.

**Large blocks.** In the standard profile, sizes from 36 to 64 KiB in 4 KiB steps and powers of two up to 1 MiB have separate FIFO queues. Sixteen general slots handle other sizes by best fit. Up to 32 threads can each cache 1 MiB. A thread that finds all lanes busy uses shared storage and retries on later requests. Each lane keeps at most one block per size except at 64 KiB. On the eighth 64 KiB return, a thread detaches the batch and releases its lock. It tries the issuing lane of the last block once. A busy, closed or full lane sends the batch to the shared queue instead. A receiving lane can hold up to 16 of these blocks within its 1 MiB limit. Lane numbers are locality hints. The domain owns their storage, and an exiting thread closes its lane to transfers before draining it. Thread exit offers cached blocks to the shared queues. Thread collection releases the local cache directly, and forced domain collection can drain all large-block caches while their threads are still running.

With at least eight attached heaps on x86-64 Linux, the standard profile also returns the first block of an irregular size directly to the OS. Each heap remembers returned page counts modulo 64 and clears this history every 256 frees. A repeated size, even in an alternating sequence, can use the normal queues. A collision allows earlier reuse under the same byte limits. Powers of two, detached threads and the hardened profile keep their usual behavior.

All large-block spares share a **16 MiB ceiling**. Local blocks and credit for the next free can occupy at most 12 MiB of it. This leaves at least 4 MiB outside the thread caches for shared reuse, including requests such as 200 KiB that have no local bin. A transfer changes which cache owns the charge. Statistics exclude unused credit.

The ordinary shared allowance is 1/32 of the recent peak, clamped to 4–16 MiB. For shared returns, the domain takes the larger of that allowance plus actual local charges and 1 MiB per occupied lane. It applies the 16 MiB ceiling and subtracts any loan to empty pages. Local returns and queues with at least three entries can borrow against the recent peak within the 16 MiB ceiling. Local returns do not deduct loans to empty pages. The next sweep checks those pages against their updated allowance. When more than 12 lanes are occupied, only the first eight keep unused credit on a cache hit. The others release it so workers can share the space. Memory pressure disables admission. Hardened reservations retain their individual guards and scrubbing policy.

On Linux, the standard profile can refill power-of-two sizes from 64 KiB through 1 MiB. For each run of requests of the same rounded size, the heap counts only lane-cache misses toward the refill threshold. A request served by the shared queue still counts. The threshold is `16 MiB / rounded size`, clamped to 8–256 misses. That gives 256 misses at 64 KiB, 128 at 128 KiB and 16 at 1 MiB.

The allocator waits for this threshold if another class has shared spares, or if the previous run had at least two lane-cache misses totaling less than 16 MiB. A run can empty its queue before any of its blocks come back. Delaying the next group leaves space for those returns. The 64 KiB class always waits because its lane can hold seven returns before transferring a batch. In other cases an empty shared pool can refill on request two.

Under the requested queue’s lock the allocator checks for an exact match and atomically reserves room for the whole 2 MiB group. Other spares reduce the remaining allowance by their actual size. The allocator releases the lock before mapping. Local blocks and unused credit count toward the same 16 MiB ceiling.

The allocator maps three extra OS pages and unmaps one or two pages at each end so the group straddles a 2 MiB boundary. The gaps prevent a complete 2 MiB huge page from fitting inside the group. Both separated groups and individual reservations follow the system’s huge-page policy. A growing buffer can therefore use huge pages after `mremap`, even when it started as a group piece. Smaller transparent huge pages can reduce faults on full writes and increase RSS on sparse writes. Requests with stricter alignment can reuse a piece only if its address meets that alignment. Other systems reserve each block separately.

Alternating sizes can bypass group refill. On a system with 4 KiB pages, consecutive top-down mappings leave gaps of just 4–8 KiB. A 64 KiB block or metadata chunk cannot fill a gap and merge with the neighboring groups. Individual mappings can still merge with each other. With transparent huge pages set to `always`, deferring all writes until after a run of individual reservations can still fault huge pages across those reservations.

When other sizes leave less than 2 MiB under the shared allowance or the 16 MiB ceiling, the same fallback to individual mappings applies and THP `always` can still increase RSS on sparse writes.

Each separated group normally costs one Linux virtual memory area (VMA). The limit is **8,192 separated groups per domain** (16 GiB when full). A group counts until its last piece is unmapped or moved, even if the spare cache holds that piece.

At the limit, a refill uses one contiguous mapping sized to the remaining allowance, rounded down to whole blocks and capped at 16 MiB. It still needs at least 2 MiB of room. Linux can merge adjacent batches to keep the VMA count low. Only these batches receive `MADV_NOHUGEPAGE` before the allocator hands out any pieces. This keeps sparse writes cheap across the merged range. A buffer grown from a batch piece inherits that policy on remap. If the mapping or advice fails, allocation can still fall back to an individual reservation.

Batch pieces use no separated group slots. Both kinds of mapping allow independent release of each piece, so a partial release can split a mapping. Other domains and unrelated mappings also count toward the process-wide `vm.max_map_count`.

A fresh piece can satisfy a zeroed allocation without writing to the mapping. The first allocation consumes that guarantee, even for an ordinary request. If the piece returns to the cache, the next zeroed allocation clears all requested bytes. Forced collection releases idle pieces even when a neighbor is still live.

**Failure.** When the system refuses memory, the engine returns everything it can, tries once more, and then returns null. It never panics.

**Threads without state.** A thread that has no heap yet, or not any more, uses a shared one that keeps nothing. So thread destructors can allocate and free.

## Limits

- After `fork` in a process with several threads, the child can not allocate before `exec`. Signal handlers can not allocate.
- Systems with pages above 64 KiB give each small block a reservation of its own: correct, but slow.
- Under `--allocator=forge`, invalid frees are not detected in general: local free-list links use address-coupled encoding (`next ^ key ^ (slot_addr >> 3)`), immediate local double-frees (`block == head`) abort, and a free of an address outside of the allocator aborts. Use `--allocator=forge-hardened` for deterministic double-free, interior-pointer, and tail-canary detection, payload scrubbing, FIFO quarantine, and bilateral large-block guards.
- A freed large block that exceeds the remaining spare budget goes back to the OS immediately. The spare budget ranges from 4 MiB to 16 MiB. Memory pressure disables admission.

## Tests

```sh
cargo test -p forge-alloc-core -p forge-alloc-os -p forge-alloc-abi
```

| Test | What |
|---|---|
| `classes` | Every size up to 64 KiB with every alignment up to 64 KiB against a linear search, and the frozen layout identity |
| `oracle` | 100,000 random operations for each seed on simulated systems (Linux with 4 and 64 KiB pages, macOS, Windows, 2 MiB pages): contents, overlap, accessible memory, and exact accounts. Then a refused request at each call to the system, once and from there on |
| `limits` | Retention and collection, mixed-size refills, reuse across runs of 1 MiB blocks mixed with 64 or 128 KiB blocks, refill timing after 15 and 16 MiB runs, lane reuse after thread exit, four workers alternating 1 MiB and 200 KiB, and shared reuse across 24 and 64 idle workers |
| `remote_model` | Every interleaving of a small model of the hardened remote stack |
| `paths` | Every path of the engine once, small enough for Miri with strict provenance (the command is in the file) |
| `stress` | Real threads on the real system: sizes around each class with each alignment, 1 to 8 threads with 0, 50 and 100% remote frees, short threads, concurrent 64 KiB batch returns during collection and exit, exit hooks, nothing left after a collection |
| `global` | A Rust test program that runs on the allocator |
| `sparse` | Linux standard profile. Checks zeroed buffers, dirty cache reuse, RSS for immediate and deferred writes to equal-size buffers, sparse writes after a cache hit on the same or another thread, 1,000 sparse 1 MiB buffers with a 200 KiB spare still cached, sparse writes with alternating sizes and VMA growth with mixed sizes. Opt-in tests cover two successive 256 MiB growing vectors with THP set to `always`, sparse writes past the group limit, half-full groups and VMA counts with 140,000 live 1 MiB buffers and 266,240 live 64 KiB buffers |
| `huge_pages` | Linux mapping flags for separated groups and batches after the group limit |
| `c_sdk` | The static library with a C program |

`cargo bench -p forge-alloc-abi` compares it with the allocator of the system. Each scenario runs in processes of its own, in turns, and the table has medians.

## Linux ARM64 measurements

### Size-specific refills and cross-thread reuse

The following service measurements used the earlier threshold of three requests. Nine randomized rounds compared the standard and hardened profiles with jemalloc, mimalloc and glibc. Each process ran on six virtual CPUs with a 3 GiB limit and 4 KiB pages. The host enabled 16 KiB transparent huge pages and used `madvise` for 2 MiB pages. All five processes in each round produced matching checksums.

The two CPU columns are medians in µs per operation. The remaining columns are median within-round changes for Forge standard relative to jemalloc. Higher throughput and lower CPU, p99 and RSS are favorable. RPC and transfer latency include queue time. RSS uses the median of samples between 50% and 95% of the run, or the final reading if the window contains no samples.

| Workload | Forge CPU | jemalloc CPU | Throughput | CPU/op | p99 | RSS |
|---|---:|---:|---:|---:|---:|---:|
| RPC 8 | 2.2899 | 2.3847 | +13.15% | -8.42% | +7.37% | -53.64% |
| RPC 12 | 2.4225 | 2.5382 | +14.89% | -7.29% | +1.35% | -57.32% |
| 4P → 4C | 0.8905 | 0.8899 | -13.79% | +2.00% | +30.11% | -9.31% |
| 6P → 6C | 0.7163 | 0.7985 | -5.54% | -7.82% | -16.45% | -18.38% |
| 32 classes | 0.0673 | 0.0643 | -6.28% | +0.29% | +0.00% | -1.32% |
| 64 KiB full | 1.2410 | 1.2624 | +4.86% | -6.10% | -4.43% | -6.20% |
| 1 MiB full | 21.0069 | 21.0755 | +1.26% | +1.47% | -4.99% | -14.75% |
| 64 KiB sparse | 0.0774 | 0.2352 | +193.72% | -66.61% | -30.22% | -39.74% |
| 1 MiB sparse | 0.0757 | 0.3001 | +201.75% | -76.57% | -71.53% | -85.87% |

Forge standard had both higher throughput and lower CPU per operation on five of nine workloads. Its steady RSS was lower than both jemalloc and mimalloc on all nine. After a 519.375 MiB burst with 5% of objects retained, median RSS at five seconds was 208.29 MiB for standard, 204.26 MiB for hardened, 543.21 MiB for jemalloc, 424.61 MiB for mimalloc and 298.60 MiB for glibc. The host was shared and heavily loaded. Small differences and latency tails can vary between runs.

With the size-dependent threshold, one thread allocating two, four or eight 1 MiB buffers followed by eight 64 KiB buffers and releasing them in reverse order incurred zero minor faults per round after warm-up. The fixed threshold of eight requests had caused 64, 195 and 448 minor faults per round respectively. These are medians of nine Linux ARM64 runs with one write per 4 KiB page.

All eight sparse tests passed on each of three Debian 13 ARM64 boots with 768 MiB, THP set to `always` and a limit of 65,530 VMAs. In separate measurements, retaining one spare of another size before allocating 1,000 sparse buffers of 256 KiB, 512 KiB or 1 MiB added 6.93–29.78 MiB of RSS. The second growing 256 MiB vector reached 64 KiB on request 256, started that allocation in a group and used 254 MiB of huge pages with 647–648 minor faults.

### Concurrent service workloads

The standard profile ran against `397fdb5` on six virtual CPUs with 4 KiB pages, THP set to `madvise` and 16 KiB THP enabled. Each of nine randomized rounds ran both versions in fresh processes with the same inputs and checked their results. The table shows median CPU time per operation for each version and the median throughput ratio across pairs.

| Workload | Baseline CPU | Updated CPU | Throughput ratio |
|---|---:|---:|---:|
| RPC, 8 threads | 12.363 µs | 2.267 µs | 4.54× |
| RPC, 12 threads | 12.696 µs | 2.569 µs | 4.09× |
| 64 KiB, full writes | 2.109 µs | 1.217 µs | 1.62× |
| 1 MiB, full writes | 18.381 µs | 17.308 µs | 1.03× |
| 64 KiB, sparse writes | 1.019 µs | 0.135 µs | 4.72× |
| 1 MiB, sparse writes | 0.415 µs | 0.099 µs | 3.55× |

RPC used one producer per consumer. The buffer workloads used eight workers, with sparse writes touching the first and last bytes. Median RSS for 12-thread RPC rose from 21.0 to 32.9 MiB. The host was shared, so small changes and tail latency can vary between runs.

### Earlier FIFO and transfer measurements

The standard profile ran on six virtual CPUs with 4 KiB pages and transparent huge pages set to `madvise`. Times are medians of 11 fresh processes after one warm-up, in randomized order. The baseline is the allocator at `5f75aa2`. Each FIFO workload allocates 1 GiB in total, writes and checks the ends of each buffer and a word per 4 KiB, then frees each batch in order.

| Buffer size | Buffers per batch | Baseline | Updated allocator | Speedup |
|---|---:|---:|---:|---:|
| 4 KiB | 256 | 45.53 ms | 2.95 ms | 15.44× |
| 64 KiB | 256 | 62.85 ms | 4.13 ms | 15.22× |
| 1 MiB | 16 | 35.66 ms | 4.09 ms | 8.71× |

The 64 KiB and 1 MiB rows were rerun after changing group placement. The 4 KiB workload uses a separate allocation path.

With 4,194,304 transfers of 64-byte blocks in batches of 256, one producer and one consumer took 41.61 ms, down from 75.48 ms. Four pairs took 14.80 ms, down from 30.60 ms. In batches of 16, one pair took 868.89 ms versus 897.28 ms at baseline. Run times overlapped widely at this batch size.

The unbatched `transfer_1_pair` workload regressed from 39.49 to 51.64 ns per transfer. It passes one million 64-byte blocks through a queue with 4,096 slots. The `churn_mixed` median was 80.22 ns per operation for both allocators.

Under a 512 MiB memory limit, three runs on each of two Linux ARM64 kernels completed with zero OOM events. The table shows median process RSS. Each sparse write covers the first 200 bytes of a buffer.

| Workload | Linux 7.2, `madvise` | Debian 13 Linux 6.12, `always` |
|---|---:|---:|
| 1,000 × 1 MiB, every zeroed byte checked | 13.0 MiB | 12.8 MiB |
| 1,000 × 1 MiB, sparse writes | 28.6 MiB | 16.8 MiB |
| 8,000 × 64 KiB, sparse writes | 132.4 MiB | 38.6 MiB |

With `madvise`, keeping one buffer in 32 and forcing collection left 11.4 MiB charged to the memory cgroup.
