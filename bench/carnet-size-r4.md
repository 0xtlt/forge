# Forge R4 generated binary size

Baseline 5489eb7. The branch ships the baseline compiler. Commit 167dc41 tested folding equivalent function graphs after inlining. It saved 60,864 text bytes and 64,016 file bytes in carnet. Paired testing measured a +0.169% change in instructions for opening a 10,000-node design (95% paired bootstrap interval +0.111% to +0.618%). I removed the optimization under the per-scenario instruction gate. The forge-opt tests passed on the candidate (273 passed, four ignored) and after restoring R3 (272 passed, four ignored). Realworld and synbench reproduced R3 byte for byte. A separate constant-packing experiment raised typing instructions. All sizes below are bytes. Candidate columns and counter deltas describe the graph-folding experiment. The R3 columns also give the shipped sizes.

## Executables

| Workload | LLVM text | R3 text | Candidate text | Δ text vs R3 | LLVM file | R3 file | Candidate file | Δ file vs R3 |
|---|---|---|---|---|---|---|---|---|
| carnet | 8,525,632 | 9,842,352 | 9,781,488 | -60,864 | 13,156,064 | 13,310,256 | 13,246,240 | -64,016 |
| realworld | 780,464 | 890,864 | 890,864 | +0 | 1,564,544 | 1,676,848 | 1,676,848 | +0 |
| synbench | 784,860 | 774,704 | 774,704 | +0 | 1,079,120 | 1,072,160 | 1,072,160 | +0 |

## Carnet function families

| Family | Forge-only bodies | Forge-only bytes | LLVM-only bodies | LLVM-only bytes |
|---|---|---|---|---|
| Other generics and trait implementations | 1,347 | 1,638,460 | 1,804 | 790,096 |
| Closures and shims | 268 | 520,904 | 326 | 164,680 |
| Outlined slow paths | 764 | 351,568 | 0 | 0 |
| Other named functions | 94 | 188,720 | 103 | 61,288 |
| Drop glue | 303 | 54,752 | 1,392 | 217,720 |
| Shared generic implementations | 119 | 51,252 | 0 | 0 |
| Cold-call argument forwarders | 1,060 | 16,116 | 0 | 0 |
| Outlined cold helpers | 26 | 1,496 | 0 | 0 |
| Total | 3,981 | 2,823,268 | 3,625 | 1,233,784 |

I split linked Mach-O text at LC_FUNCTION_STARTS and local symbols, counted each address interval once, and included padding in its interval. Aliases are alternate names for one address. One-to-one matching uses Rust v0 paths, implementation disambiguators and instantiating crate, with build hashes and Forge collision suffixes normalized. A second pass matches the same source instantiation across emitting crates. A forensic R3 build exposed the names of compiler-generated helpers and reproduced every byte of __text. It identified 1,060 cold-call argument forwarders and 119 shared generic implementations. The remaining unnamed 320-byte ring assembly interval matched LLVM byte for byte between the same two named functions and was counted as shared. Closure and shim rows include generic bodies specialized on closure types. This yields a slightly different total from an ordinary display-name comparison.

## Why the Forge-only bodies remain

| Evidence for corresponding source function | Forge bodies | Forge bytes |
|---|---|---|
| LLVM inlined, no matching out-of-line body | 1,186 | 1,810,092 |
| Eliminated between the first two fat-LTO GlobalDCE passes | 510 | 476,184 |
| Outlined slow paths | 764 | 351,568 |
| Extra copy of an LLVM-linked source function | 79 | 55,988 |
| Shared generic implementations | 119 | 51,252 |
| Definition removed by GlobalDCE | 95 | 26,852 |
| Definition removed by MergeFunctions | 105 | 26,216 |
| Cold-call argument forwarders | 1,060 | 16,116 |
| Early library definition eliminated, pass unassigned | 33 | 7,380 |
| Outlined cold helpers | 26 | 1,496 |
| LLVM rustc mono item observed; later pass unassigned | 3 | 112 |
| Native machine-outliner helper | 1 | 12 |

The LLVM reconstruction reproduced the supplied best binary’s __text SHA-256, c9c4048cff2683e3ba58e92291022d5445011a3c2f90e4e730a10f1fcf6a43f1. I recorded pre-link inline remarks across the dependency graph and function definitions immediately before and after LLVM module passes. The inlining row requires an inline remark or an inline-pass deletion and absence of a matching linked body. It can include a body eliminated only after further optimization. Rows are exclusive. An explicit merge takes precedence over inlining evidence. A function with both inlining and GlobalDCE evidence goes in the inlining row. For 476,184 bytes, the definitions disappeared between the first two fat-LTO GlobalDCE passes. Several optimizations run in that interval, including interprocedural inlining. Source-level correlation cannot distinguish all crate-local copies. Three Rust bodies absent from the captured IR lists still appeared in rustc’s LLVM mono-item output. I found no demonstrated never-instantiated Rust source family.

Across the candidate’s text, ordinary generic and trait bodies shrank by 43,388 bytes, drop glue by 6,276 and named slow paths by 2,780. The complete text reduction was 60,864 bytes.

## Incoming references

| Strongest incoming evidence | Bodies | Forge-only bytes |
|---|---|---|
| Direct branch | 3,534 | 2,752,480 |
| Data rebase | 396 | 65,232 |
| Address materialized in code | 51 | 5,556 |

A direct branch or tail branch reached 2,752,480 bytes. Every other unmatched interval had a dyld data rebase or an address materialized using ARM64 code. No orphan was established. From the native or Rust main entry, direct branches alone reach 1,759,844 unmatched bytes. Adding materialized code addresses reaches 1,774,264 bytes. Allowing loader-rebased function pointers as additional roots reaches all 3,981 bodies, with no isolated direct-call cycle left. Address-taking alone does not prove execution.

## Carnet Mach-O sections

| Section | LLVM | R3 | Candidate | Δ vs LLVM | Δ vs R3 |
|---|---|---|---|---|---|
| __TEXT,__text | 8,525,632 | 9,842,352 | 9,781,488 | +1,255,856 | -60,864 |
| __TEXT,__stubs | 2,544 | 2,556 | 2,556 | +12 | +0 |
| __TEXT,__stub_helper | 2,568 | 2,580 | 2,580 | +12 | +0 |
| __TEXT,__gcc_except_tab | 375,980 | 403,076 | 402,444 | +26,464 | -632 |
| __TEXT,__const | 530,760 | 601,408 | 601,408 | +70,648 | +0 |
| __TEXT,__cstring | 106,199 | 48,420 | 48,420 | -57,779 | +0 |
| __TEXT,__unwind_info | 129,608 | 77,904 | 77,192 | -52,416 | -712 |
| __TEXT,__eh_frame | 702,912 | 44,732 | 44,732 | -658,180 | +0 |
| __DATA_CONST,__const | 195,680 | 195,992 | 195,816 | +136 | -176 |
| __DATA_CONST,__got | 56 | 64 | 64 | +8 | +0 |
| __DATA,__la_symbol_ptr | 1,696 | 1,704 | 1,704 | +8 | +0 |
| __DATA,__data | 19,376 | 22,976 | 22,976 | +3,600 | +0 |
| __DATA,__thread_vars | 312 | 408 | 408 | +96 | +0 |
| __DATA,__thread_data | 128 | 192 | 192 | +64 | +0 |
| __DATA,__thread_bss | 424 | 464 | 464 | +40 | +0 |
| __DATA,__bss | 1,408 | 1,560 | 1,560 | +152 | +0 |
| __DATA,__common | 8 | 88 | 88 | +80 | +0 |

Segment file sizes include alignment. The BSS and common rows above describe virtual storage.

| Segment | LLVM file bytes | R3 file bytes | Candidate file bytes |
|---|---|---|---|
| __PAGEZERO | 0 | 0 | 0 |
| __TEXT | 10,387,456 | 11,026,432 | 10,977,280 |
| __DATA_CONST | 196,608 | 196,608 | 196,608 |
| __DATA | 32,768 | 32,768 | 32,768 |
| __LINKEDIT | 2,539,232 | 2,054,448 | 2,039,584 |

## Retired instructions and cycles

The carnet harness reads process-wide Darwin rusage counters at the bench executable’s original Instant::now and Instant::elapsed call sites. Each run reports the median operation in each of the seven named scenarios. The comparison interleaves binary order. It includes all threads during sync. Cycles and wall time vary with other work on the shared machine. For realworld and synbench, the input, stable compiler path and a freshly cleared target and Forge store were held constant. The small executables were timed in alternating order with /usr/bin/time -l and their stdout was checked on every run.

| Workload or carnet scenario | Pairs | Retired instructions | Cycles |
|---|---:|---:|---:|
| Open 5,000-block page | 72 | +0.024% [-0.019%, +0.069%] | -0.102% [-0.922%, +0.444%] |
| Typing, per key | 72 | +0.013% [-0.099%, +0.116%] | -0.428% [-0.971%, +0.225%] |
| Sync 1,000 updates | 7 | +0.646% [-0.677%, +1.234%] | +3.167% [+2.018%, +3.828%] |
| Compact 1,000 updates | 7 | +0.110% [-0.224%, +0.503%] | -0.188% [-1.253%, +1.318%] |
| Open 10,000-node design | 7 | +0.169% [+0.111%, +0.618%] | +0.302% [-2.266%, +1.611%] |
| Import 1,000 design updates | 7 | +0.050% [-0.134%, +0.100%] | +0.022% [-0.170%, +0.302%] |
| Local design edit, per operation | 7 | -0.529% [-0.793%, +0.783%] | -1.687% [-2.568%, +2.280%] |
| realworld | 41 | +0.032% [-0.007%, +0.081%] | -0.420% [-1.042%, +0.996%] |
| synbench | 13 | +0.037% [-0.056%, +0.083%] | -0.353% [-1.193%, +0.459%] |

The estimate is the paired median percentage change. Brackets give the 95% percentile interval from resampling whole pairs. The page and typing comparison rotated all six orders of R3, the graph-folding build and the discarded constant-packing candidate. The probe buffered observations in memory and stopped only after both original scenarios had completed their own checks. For the other five scenarios the original binary ran to completion.

The discarded candidate measured +0.231% [+0.146%, +0.385%] more typing instructions. It saved another 8,192 constant bytes and 16,512 file bytes. Both small graph-folding binaries matched the R3 reference byte for byte.


## Three remaining leads

1. Of the bodies with LLVM inlining evidence, 1,245,404 Forge bytes have just one incoming direct branch. Compare post-register-allocation caller and callee sizes, including spill and unwind code, before accepting larger single-site inlines. Raising the single-site limit from 1,000 to 5,000 grew text by 84,928 bytes from the graph-folding build.

2. Serde-related names account for 623,656 bytes of the broad generic family in the R3 binary. Loro accounts for 472,164 more bytes. Probe differing call targets inside those functions. A relocation-normalized scan of Forge-emitted code found roughly 0.30 MB of repeated instruction sequences differing in call targets. Substituting a generic indirect call adds work on exercised paths.

3. Forge emitted 764 separate slow-path bodies totalling 351,568 bytes. Count dynamically taken fast/slow edges and measure the combined wrapper and helper size. Start with split functions whose wrapper survives and whose helper has only one caller.
