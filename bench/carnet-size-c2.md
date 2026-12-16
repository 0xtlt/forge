# Forge binary sizes, cycle 2

Carnet shrank on all five targets, by 58,128 to 2,418,907 bytes. Arm64 synbench finished below cargo best by 7,856 bytes on macOS and 6,176 bytes on Linux. All five carnet and realworld binaries remain larger than cargo best. Native Mac carnet is 62,608 file bytes and 1,309,168 text bytes above its reference.

All values are bytes from linked release executables. Baseline is `554a72b`. Each cell gives **baseline → final (cargo best)**. The reference uses fat LTO and one codegen unit. The Apple Silicon host used its native CPU for arm64. Intel cross-builds used the reproducible `x86-64-v2` CPU. Windows sizes are PE files cross-linked with GNU binutils 2.40. These toolchain and build-path differences matter when comparing against cycle 1.

| Target | Carnet text | Carnet file |
|---|---:|---:|
| macOS arm64 | 9,834,800 → 9,834,800 (8,525,632) | 13,276,832 → 13,218,672 (13,156,064) |
| macOS x86-64 | 12,939,856 → 12,937,616 (9,998,672) | 16,235,520 → 16,177,392 (14,059,808) |
| Linux arm64 | 10,054,488 → 10,054,488 (8,380,448) | 14,690,520 → 14,566,504 (14,038,040) |
| Linux x86-64 | 13,185,969 → 13,183,793 (9,854,485) | 17,635,712 → 17,528,112 (14,851,720) |
| Windows x64 | 14,831,016 → 14,828,776 (10,978,952) | 23,969,911 → 21,551,004 (16,321,430) |

| Target | Realworld | Synbench |
|---|---:|---:|
| macOS arm64 | 1,676,752 → 1,673,136 (1,564,544) | 1,072,160 → 1,071,264 (1,079,120) |
| macOS x86-64 | 1,959,352 → 1,955,560 (1,734,416) | 1,181,440 → 1,180,544 (1,120,600) |
| Linux arm64 | 2,003,440 → 1,999,880 (1,925,240) | 1,215,848 → 1,214,896 (1,221,072) |
| Linux x86-64 | 2,280,128 → 2,276,368 (1,989,472) | 1,300,080 → 1,299,128 (1,212,152) |
| Windows x64 | 3,322,029 → 3,022,147 (1,762,691) | 2,321,896 → 2,296,127 (1,194,280) |

## Savings by change

| Commit | Change | Isolated measurement |
|---|---|---|
| `3e0f7c5` | Pack private read-only COFF constants with the same sole referrer and alignment. Use section-relative unwind references and compact anonymous names. | Windows carnet −2,001,903, realworld −174,320, synbench −4,716. |
| `17423b1` | Share identical function-relative exception tables within an ELF object. | Linux carnet −65,536 on arm64 and −45,056 on x86-64. Both code sizes and both panic-abort benchmarks stayed the same. |
| `b393c65` | Address packed anonymous COFF members through their section and byte offset. | Additional Windows carnet −305,388, realworld −86,940, synbench −2,358. |
| `3eac4c2` | Share identical handler-free Windows x64 unwind records. | Additional Windows carnet −49,170, realworld −34,808, synbench −17,744. Unique record addresses fell from 11,949 to 8,869. All 11,951 function ranges and their decoded unwind bytes matched baseline. |
| `6562163` | Omit the optional instantiating-crate suffix only for unique private Rust item paths in release whole-program output. | Additional carnet savings of 58,160 and 58,128 on the two Mac targets, 58,480 and 58,448 on Linux, and 60,398 on Windows. Debug, external and ambiguous names retain their original spelling. |

The first and third COFF changes give bit-identical carnet machine code, runtime-function records and unwind records. Sharing unwind recipes preserves the machine-code size and changes linked addresses. Each COFF change leaves macOS and ELF emission untouched. ELF table sharing preserves function-relative handler data and protected ranges. The symbol change only alters the object writer's local symbol spellings. The optional suffix is specified in the [Rust v0 symbol format](https://doc.rust-lang.org/rustc/symbol-mangling/v0.html#instantiating-crate).

`d711157` uses the existing arm64 literal-pool layout for x86 constants. The scalar SSE load still reads four or eight bytes through the same RIP-relative instruction. Each pool now stores only the bytes its widest user reads. x86 carnet's text section dropped by 2,240 bytes on macOS and Windows and 2,176 bytes on Linux. The standalone executable change against the previous metadata control was 0 on Intel Mac, −4,096 on Intel Linux, and −2,048 on Windows. On arm64 the algorithm and emitted layout are unchanged.

## Runtime and validation

The original native Mac carnet and its instruction-counting variant were each built at the same source path with baseline and final Forge. **Every named Mach-O section was byte-identical within each pair.** Baseline and final carnet text both have SHA-256 prefix `ca85d2ed05`. Realworld and synbench text matched as well. The native symbol-only saving comes from the link-edit data. On the same inputs and execution path, the retained changes execute the same native instructions.

The instrumented harness reads Darwin's process-wide retired-instruction counter around the original seven operations. Timing runs that hit the harness's 60-second sync timeout are excluded from comparisons.


A separate final-binary run measured the same operations in two groups, with a fixed random seed stream, two Tokio workers and a 240-second sync watchdog. The benchmark retained its original iteration counts and data sizes. The baseline column comes from a complete default-workload run.

| Scenario | Baseline, default run | Final, grouped run |
|---|---:|---:|
| Open page | 407,602,817 | 408,295,969 |
| Typing | 62,433 | 57,911 |
| Sync | 110,832,486,629 | 131,115,649,126 |
| Compaction | 385,567,058 | 375,963,269 |
| Open design | 799,526,084 | 740,244,735 |
| Import | 5,058,266,132 | 5,059,806,745 |
| Local edit | 209,538 | 201,281 |

The different grouping and seed prevent a paired percentage comparison. The full-workload A/B, `run-perf.sh` and three-run `cyc.sh` were also attempted. Sync timed out on several attempts. The next complete baseline and final runs with two Tokio workers measured +0.304%, +0.235%, -0.523%, -0.620%, -0.309%, -0.119%, +0.316% in table order. This is one comparison under load. Two complete runs of the baseline alone differed by 0.365% on page open and 0.840% on typing. The dynamic runs therefore leave the +0.2% bound unresolved. Completion-checked process-wide minima were 442,531,761,002 → 452,691,924,089 instructions and 134,334,742,267 → 137,688,850,910 cycles (2 baseline and 1 final complete runs). The section identity check establishes the native instruction stream independently of those timings. Native Windows runtime and hardware x86 per-scenario counts remain unverified.

Six Rosetta repetitions of the retained changes gave minimum realworld host instructions of 478,044,461 → 476,164,220 and synbench 11,140,004,712 → 11,167,083,792. Median paired changes were +0.327% and +0.0001% respectively. All named Intel Mac synbench sections were byte-identical. These counters include Rosetta translation, process startup and scheduling. The x86 scalar-pool change alters literal storage and relative addresses while preserving the SSE loads on each path.

The three-run standard native Mac size benchmark completed with matching program output. It reported 1,634 KiB for Forge realworld and 1,046 KiB for Forge synbench, against cargo best at 1,528 and 1,054 KiB. That run overlapped development of the rejected jump-table trial. Independent builds at the final commits supply the exact sizes in the tables. Baseline, final and cargo-best realworld and synbench outputs matched on all five targets, including cross-linked PE execution under Wine.

Final release testing passed 160 tests on the native Mac, including the touched backend crates, and 98 Forge end-to-end tests each on Intel Mac and both Linux architectures. All 96 Mac Rust fixture comparisons matched LLVM at O0 and O3. Both Linux architectures matched on all 24 fixtures at both levels, including the arm64 CRC fixture built with its target feature and the x86 128-bit atomic fixture using CX16 and libatomic. The jump-table trial also passed 20 panic-unwind comparisons per Mac/Linux target.

Under Wine, 66 of 68 Windows Rust/unwind comparisons matched, including two isolated reruns after Rosetta emitted an intermittent GDT diagnostic. The outstanding fixture is `simd_f16_x86` at O0 and O3. The LLVM reference assertion fails under Rosetta at both levels on baseline and final builds. The Forge binary exits successfully. These two comparisons need the physical PC.


## Rejected experiments

| Trial | macOS arm64 carnet text / executable change | Reason |
|---|---:|---|
| Inline single-caller sites after compiling the caller and callee | +2,624 / −12,912 | The 136 accepted sites predicted a total savings of 8,931 bytes before linking. Linker folding and surviving bodies erased that prediction. |
| Discount foldable bodies and require at least 32 code bytes and 48 total bytes gained | −12,352 / −37,280 | One complete interleaved pair gave −0.134%, **+0.245%**, −0.700%, −0.091%, −0.271%, −0.052% and **+0.407%** in the scenario order above. Typing and local edits exceeded the +0.2% gate. MinGW realworld and synbench also gained 34,064 and 42,240 code bytes as unused callees survived linking. |
| Remove unused callees after recompiling their sole caller | −12,864 / −37,280 | Windows carnet saved 27,075 executable bytes against the packed-COFF control. The additional compiler work and the per-scenario runtime gate still require independent validation. |
| Use signed byte entries for backwards arm64 jump targets and 1/2/4-byte x86 switch entries | −2,688 / 0 against the final symbol control | x86 Mac and Linux realworld and synbench each saved another 4,096 bytes. Windows saved 2,560 and 3,584 bytes. Six interleaved Rosetta runs increased realworld host instructions by 1.127% and synbench by 0.262% (median paired changes versus baseline). The corresponding realworld minimum grew from 478,044,461 to 484,595,580. Native Mac carnet timed out during the sync scenario under load. |
| Derive caller-saved register masks for leaves, repack saved registers, or omit frames on small stack leaves | −1,728 / 0, 0 / 0, −128 / 0 respectively | None reduced the linked carnet executable. |

## Three remaining leads

1. Measure inline candidates in their actual linker folding group. Charge the replacement for every out-of-line copy that survives. Rank by bytes saved per recompilation and exclude sites reached by the typing and local-edit kernels until those paths pass the instruction gate.
2. Profile the approximately 0.30 MB of structurally repeated serde/Loro code with different relocation targets. Restrict initial sharing to cold slow paths and compare call, return and spill counts at the individual sites.
3. Extend COFF constant packing from identical sole owners to identical small sets of owners. Final Windows carnet still carries 753,264 COFF symbol-record bytes and a 2,540,844-byte string table. Verify dead-section collection by linking independent subsets.

## Physical Windows follow-up

The SSH probe timed out. Run the following from this branch after the box is accessible. The helper confines remote work to `C:\forge`. Stage the same benchmark input and carnet checkout under that directory.

```sh
W=path/to/win.sh
S=path/to/scratch
git archive HEAD | "$W" run forge 'tar.exe -xf -'
COPYFILE_DISABLE=1 tar --no-mac-metadata -C "$S" --exclude=.git --exclude=target -cf - big.rs carnet/src carnet/pathfinder_simd | "$W" run forge 'tar.exe -xf -'
"$W" run forge 'call forge-round-env.cmd && set CARGO_BUILD_JOBS=16&& cargo build --release -p forge-tool -p rustc_codegen_forge -j 16 && cargo test --release -p forge-object -p forge-x86_64 -p forge-codegen -j 16'
"$W" run forge 'call forge-round-env.cmd && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64.ps1 -Suite All -Backend target\release\rustc_codegen_forge.dll && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64-ffi.ps1 -Backend target\release\rustc_codegen_forge.dll && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64-rust-abi.ps1 -Backend target\release\rustc_codegen_forge.dll && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64-workloads.ps1 -Backend target\release\rustc_codegen_forge.dll -Frontend target\release\forge.exe'
"$W" run forge 'call forge-round-env.cmd && python bench\cargo_vs_forge.py --runs 3 --work target\size-c2 --input big.rs'
```

Use this in the same shell to rebuild both carnet controls on the physical CPU and record PE sizes and the seven-scenario output.

```sh
"$W" run forge 'call forge-round-env.cmd && python -' <<'PY'
import os, pathlib, re, struct, subprocess

root = pathlib.Path.cwd()
src = root / "carnet/src"
manifest = src / "Cargo.toml"
manifest.write_text(re.sub(r"(?m)^pathfinder_simd = .*?$",
    "pathfinder_simd = { path = '../pathfinder_simd' }", manifest.read_text(encoding="utf-8")), encoding="utf-8")
binaries = []
for mode in ["forge", "best"]:
    target = root / "target" / ("carnet-c2-" + mode)
    env = dict(os.environ, CARGO_BUILD_JOBS="16", CARGO_TARGET_DIR=str(target))
    if mode == "forge":
        exe = str(root / "target/release/forge.exe")
        env.update(FORGE_BACKEND=str(root / "target/release/rustc_codegen_forge.dll"),
            FORGE_STORE=str(target / "store"), FORGE_EXPERIMENTAL_WINDOWS="1")
    else:
        exe = "cargo"
        env.update(CARGO_PROFILE_BENCH_LTO="fat", CARGO_PROFILE_BENCH_CODEGEN_UNITS="1",
            RUSTFLAGS="-Ctarget-cpu=native")
    result = subprocess.run([exe, "bench", "-p", "carnet-bench", "--bench", "perf",
        "--no-run", "--target", "x86_64-pc-windows-gnu", "-j", "16"],
        cwd=src, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    path = src / re.search(r"Executable benches[/\\]perf\.rs \((.+)\)", result.stdout)[1]
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 60)[0]
    count = struct.unpack_from("<H", data, pe + 6)[0]
    first = pe + 24 + struct.unpack_from("<H", data, pe + 20)[0]
    text = next(struct.unpack_from("<I", data, h + 8)[0] for h in range(first, first + count*40, 40)
        if data[h:h+8].rstrip(b"\0") == b".text")
    print(mode, "file", len(data), "text", text, flush=True)
    binaries.append((path, env))
for i in range(3):
    for path, env in binaries[::1 if i % 2 == 0 else -1]:
        subprocess.run([path], cwd=src, env=env)
PY
```
