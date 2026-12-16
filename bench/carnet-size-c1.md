# Carnet size round, November 20

Carnet shrank by 33,024 executable bytes. Its machine code is still 1,310,320 bytes larger than cargo best, and its executable is 121,024 bytes larger. Only macOS arm64 synbench beat cargo best among the standard release comparisons below.

The reference is a fresh build of Forge at `846eba7`. The measured code change is `90f9f8e`. Cargo best uses fat LTO, one codegen unit and the native CPU. Sizes are executable bytes. Runtime comparisons use the same seven carnet scenarios on the shared Apple Silicon host.

## Executable sizes

| Workload | Baseline Forge | Coalesced unwind ranges | Rejected cold-leaf trial¹ | Cargo best |
|---|---:|---:|---:|---:|
| macOS arm64 carnet code | 9,835,952 | 9,835,952 | 9,835,632 | 8,525,632 |
| macOS arm64 carnet executable | 13,310,112 | 13,277,088 | 13,275,936 | 13,156,064 |
| macOS arm64 realworld | 1,676,848 | 1,676,848 | 1,676,768 | 1,564,544 |
| macOS arm64 synbench | 1,072,160 | 1,072,160 | 1,072,160 | 1,079,120 |
| Windows x64 realworld | 2,794,258 | 2,794,258 | 2,794,136 | 1,735 KiB |
| Windows x64 synbench | 1,817,968 | 1,817,968 | 1,817,968 | 1,195 KiB |

¹ The cold-leaf trial ran on top of the initial unwind change. Five interleaved pairs measured +0.411% local design instructions, exceeding the +0.2% limit.

The release profiles for realworld and synbench select panic abort. On x86-64 macOS their baseline sizes were 1,975,688 and 1,181,440 bytes. On Linux arm64 they were 2,003,552 and 1,215,848, and on Linux x86-64 they were 2,296,544 and 1,300,080. The metadata change gave the same sizes on these builds. The cold-leaf candidate reduced realworld by 80, 96 and 96 bytes respectively, with the same synbench sizes. The macOS x86-64 builds used the Forge backend directly and ran under Rosetta.

## Exception tables under panic unwind

The existing arm64 pass could cover instructions between protected calls with the same handler. The candidate also recognizes a direct branch-and-link relocation to a function declared nounwind. On x86-64, direct calls carry the same nounwind fact into the emitter. The emitter records calls that could throw and trap sites, then remaps their offsets when it shortens branches. Both architectures use the same range coalescer. A C++ fixture throws separately from each of two protected calls and an intervening unprotected call.

| Target | realworld exception bytes | synbench exception bytes | realworld file delta | synbench file delta |
|---|---:|---:|---:|---:|
| macOS arm64 | 24,652 → 22,620 | 48,064 → 42,092 | 0 | 0 |
| macOS x86-64 | 43,880 → 24,524 | 79,224 → 45,012 | −20,480 | −32,768 |
| Linux arm64 | 25,380 → 23,368 | 50,196 → 44,040 | 0 | 0 |
| Linux x86-64 | 44,548 → 24,992 | 81,576 → 46,816 | −20,480 | −36,864 |
| Windows x64 | 75,576 → 64,940 | 123,028 → 90,672 | −10,752 | −32,256 |

The original x86 implementation kept every direct call as a boundary. Recognizing a declared nounwind direct call saved another 4,096 executable bytes on each Mac x86-64 benchmark, another 4,096 and 8,192 bytes on Linux x86-64, and another 2,048 and 4,608 bytes on Windows.

The Windows entries measure the complete PE `.xdata` section. On carnet the arm64 exception table fell from 403,332 to 362,552 bytes. All 31,238 differing words in carnet’s code were address immediates. Of these, 27,325 selected a page and 3,913 selected the offset within a page. The machine-code section kept its original size in all eight Mac and Linux unwind builds. The arm64 and x86-64 macOS panic-abort binaries for both workloads also had byte-identical machine-code sections before and after the change.

## Runtime and parity

The full harness recorded process-wide retired instructions and cycles around each measured operation. For each run we took the median operation. The table gives the median paired percentage change across 12 interleaved pairs. The last column is a separate repeat with a fixed random seed stream and two Tokio workers. All seven scenarios ran in both comparisons.

| Carnet scenario | Instructions | Cycles | Fixed-seed instructions, 6 pairs |
|---|---:|---:|---:|
| Open page | +0.040% | +2.852% | +0.156% |
| Typing | +0.051% | +2.116% | +0.056% |
| Sync updates | -0.753% | -0.287% | +0.117% |
| Compaction | +0.093% | +1.431% | +0.131% |
| Open design | +0.045% | -0.795% | -0.022% |
| Local design edit | +0.174% | -0.231% | -0.099% |
| Import design updates | +0.030% | -0.772% | +0.028% |

The first eight default-workload pairs gave +0.214% for compaction and +0.242% for local design edits. Four additional pairs gave -0.065% and -0.398%. Independent repeats of the page and typing operations (35 pairs) measured +0.110% and +0.152%. Running the design portion alone with its original data and checks (14 pairs) measured -0.040% to open, -0.189% to edit and +0.058% to import.

A fresh `cyc.sh` run overlapped a sync timeout and counted that incomplete process. Repeating its Darwin counters with three complete runs per binary and two Tokio workers gave 446,599,898,910 → 445,068,478,096 retired instructions (-0.343%) and 127,947,141,394 → 137,227,623,475 cycles (+7.253%). The minimum for each metric was taken independently.

With the default Tokio worker count the corresponding minimum from three complete runs was 426,897,153,377 → 443,199,352,396 retired instructions (+3.819%) and 126,238,088,417 → 131,292,214,565 cycles (+4.004%).

The supplied `run-perf.sh` also ran three rounds. Its baseline and candidate scenario minima in order of page, typing, sync, compaction, design open, import and local edit were 206.61 → 63.20 ms, 2.96 → 3.08 µs, 25,893.65 → 21,797.69 ms, 43.13 → 48.36 ms, 155.62 → 237.11 ms, 802.68 → 1,839.78 ms and 15.67 → 15.42 µs. Wall time and cycles varied with concurrent work.

The final build passed 37 touched backend crate tests and 98 Forge end-to-end tests on each Mac and Linux architecture. All buildable Rust fixture outputs matched LLVM at O0 and O3. The stock Linux x86-64 target caps atomic width at 64 bits. The additional atomic128 check rebuilt std with a 128-bit maximum and CX16 and linked libatomic. Its O0 and O3 outputs also matched. The Linux arm64 inline-assembly fixture used its required CRC target feature. The physical Windows PC passed 66 Rust fixture comparisons, the FFI and Rust ABI checks, and the build/install workloads. The standard three-run size benchmark ran on the initial implementation. A fresh build confirmed the same panic-abort file sizes after the x86 nounwind refinement. All six C++ unwind tests passed with GCC and G++ selected explicitly.

## Other experiments

Positive deltas indicate growth. Rows compare with baseline Forge unless the last column names another build. Cross-target sizes and runtime checks are included where measured.

| Candidate | Carnet code delta | File delta | Reason to stop |
|---|---:|---:|---|
| Bind identical monomorphizations before inlining | -112,768 | -127,536 | An initial realworld build hit an inliner lookup panic. After fixing the lookup, realworld shrank by 64 bytes on Mac arm64, but synbench grew by 208 bytes there and by 328 on Linux arm64. |
| Bind surviving equivalent monomorphizations after inlining | -61,760 | -80,672 | Five interleaved pairs measured +0.412% local design instructions and +0.258% design import. |
| Bind only functions outside estimated hot reachability | -44,096 | -54,544 | Two pairs measured +0.851% typing instructions and +0.216% design-open instructions. |
| Remove unused arguments from internal call interfaces | -10,432 | -560 | Five pairs measured +0.365% design-open instructions. |
| Broaden generic function sharing | -24,384 | -11,200 | Linux realworld grew 40 bytes and synbench grew 80–88 bytes. |
| Lower the cleanup threshold from 45 to 8 for shared drop glue without stack arguments | +499,712 | +633,424 | Both sizes grew. |
| Raise cleanup inlining threshold from 45 to 90 | +52,160 | +42,320 | Both sizes grew. |
| Pack constants used only by cold calls | +57,664 | +125,280 | Both sizes grew. |
| Move common literal arguments into a callee and prune its signature | +1,600 | +15,488 | Both sizes grew. |
| Share constant prefixes for panic calls | -2,496 | +32 | The executable grew. |
| Deduplicate anonymous allocation prefixes | +0 | +0 | Constant data fell 8,192 bytes without reducing the executable. |
| Reuse literal pool data | -64 | +0 | No executable size change. |
| Remove pass-through arguments at tail calls | -3,136 | +0 | No executable size change. |
| Charge for exception edges when inlining | -1,408 | +0 | No executable size change. |
| Avoid a slow helper for calls that forward register results | -640 | -1,840 | Saved 1,840 executable bytes. No runtime or cross-platform gate. |
| Pack anonymous allocations with a sole data parent | +0 | +0 | No size change. |
| Tail-merge matching invokes | +0 | +0 | No size change. |
| Extend tiny inlining for callees passed a stack address | +0 | +0 | No size change. |
| Share at least three generic bodies with cold target variation | -1,856 | +560 | Relative to the unwind change. Code fell but the executable grew. |
| Extend cold-leaf inlining to short one-call wrappers | −64 | −6,464 | Relative to the unwind change. No complete cross-platform runtime gate. |

## Three remaining size leads

1. Measure the combined caller and callee after register allocation for single-site inlining. The previous census identified 1,245,404 bytes in bodies with one incoming direct branch and LLVM inlining evidence.
2. Compare the hot paths of Serde and Loro instantiations before sharing a body. About 0.30 MB of machine sequences differ only in call targets. Sharing the whole function can change the instruction count in callers.
3. On Windows, realworld contains 6,411 retained `.rdata` section symbols and their auxiliary records, accounting for 230,796 bytes. Group constants with provably identical liveness after folding while keeping unrelated allocations independently discardable.
