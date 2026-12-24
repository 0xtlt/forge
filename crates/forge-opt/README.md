# forge-opt

Target-independent optimizer for Forge IR, providing module-level and
per-function optimization entry points for `forge` and `rustc_codegen_forge`:

* `optimize_module(&mut Module, OptLevel)` / `optimize_module_hooked_for_target(...)`:
  bottom-up inlining over the call graph, interprocedural analyses and transforms,
  the per-function pipeline in parallel, and removal of unreferenced `Local` functions.
* `optimize_module_early` / `optimize_module_early_with_policy`: early phase + inlining
  only (for deferred library compilation).
* `optimize_function(&mut Function, &ModuleDecls, OptLevel)`: per-function pipeline only.

Every pass keeps the IR verifier-clean and near-linear in function size.

## Pipeline Overview

The per-function pipeline splits into two phases:

* **Early phase** runs bottom-up (callees before callers) before inlining so callee
  costs reflect simplified bodies.
* **Late phase** runs in parallel only on surviving functions after inlining and
  dead-function elimination.

| Level | Inlining | Early phase | Late phase |
|---|---|---|---|
| O0 | `alwaysinline` only | – | – |
| O1 | `alwaysinline`; base 16 (28 leaf, 55/95 `#[inline]`, 250 single-site) | `ro_args cfg_simplify sroa muldiv instcombine cse memcpyopt dse dce jump_thread tre cfg_simplify compact` | `ro_args licm muldiv instcombine loop_loads cse memcpyopt dse ifconv eqprop jump_thread dce cfg_simplify loop_idiom rotate countdown promote dce cfg_simplify slice_cmp small_copy fsched chain_resumes layout compact` |
| O2 | base 45 (`×2` `#[inline]`, 1000 single-site, `+50%` in loops) | `ro_args cfg_simplify loop_fill sroa muldiv instcombine cse memcpyopt dse heap2stack eqprop dce deadloop peel tagphi tagsplit heapfwd jump_thread cfg_simplify rewalk instcombine cse dce tre cfg_simplify compact` | `ro_args licm coiv modiv muldiv instcombine loop_loads cse memcpyopt dse heap2stack heapfwd jump_thread loop_unswitch byte_pred ifconv dce cfg_simplify loop_idiom loop_vectorize slp instcombine carry_store dce carry_lanes jump_thread branch_dup rotate countdown promote poly_iv hoist bump sink dce chain_resumes cfg_simplify heap2stack slice_cmp small_copy reassoc fsched append_copy field_cursor pgo_switch_peel switch_branches merge_ends merge_tails tail_dup addr_sink layout compact` |
| O2 size (`-Os`/`-Oz`) | base 20 / 6 (`InlinePolicy::Size` / `MinSize`) | O2 without `SIZE_SKIPPED` | O2 without `SIZE_SKIPPED` and vectorizers |
| O3 | base 110 with few-site, footprint, benefit, and PGO hot/cold policies | as O2 | O2 plus full `unroll`, `runroll`, `range_version`, `slp_pairs`, `guarded_args`, `merge_steps`, `bit_const_diamond`, `late_path_tests`, `flag_pairs`, `packed_flags`, `length_thread`, `hot_mask_pairs`, `return_const_sink` |

## Module-Level Passes

* **Inlining & call graph (`inline.rs`)**: Tarjan SCC condensation, parallel
  dependency-counted scheduling, constant-argument pruning (`pruned_cost`), partial
  inlining of fast paths / cold tails, late devirtualized-call inlining, tiny callee
  inlining, and single-site automatic PGO hot inlining on x86-64 O3 whole programs.
* **Interprocedural analyses & transforms**:
  * `fnattr`: infers `no_write`, `nocapture`, `readonly`, `null_tested`, and `nounwind`.
  * `ipcp` / `devirt`: propagates constant integer/symbol args and devirtualizes vtable/fn-ptr calls.
  * `boolmask`: removes redundant `band x, 1` masks on module-internal `bool` lanes.
  * `argfacts`: marks private stack-slot parameters `noalias` and dereferenceable.
  * `switch_lut` / `prefix_lut`: lowers dense constant switches to lookup tables or arithmetic.
  * `crc`: recognizes bit-by-bit CRC loops and emits lookup-table / hardware-friendly sequences.
  * `cold_outline` / `cold_args` / `fastpath`: outlines cold paths and keeps leaf fast paths frameless.
  * `pgo` / `pgo_split`: PGO instrumentation, profile application, hot switch peeling, hot/cold splitting, and C3 layout.
  * `merge_funcs`: identical function folding (ICF), anonymous rodata dedup, and parameterized/shared-callee merging.
  * `sret_promote` / `dead_args`: promotes small wasm32 `sret` returns to multi-value registers and trims unused Linux x86-64 parameters.

## Key Per-Function Passes

* **Scalar & memory**: `cfg_simplify`, `sroa` (SSA promotion + partial promotion), `instcombine` (constant folding, algebraic identities, range facts, magic-number division, vector identities, `vecload`), `muldiv`, `cse` (dominator-scoped GVN, branch/window facts, load forwarding & PRE), `dse`, `dce`, `memcpyopt`, `heap2stack`, `heapfwd`, `eqprop`, `jump_thread`, `ifconv`, `tre`, `reassoc`, `fsched`, `layout`, `compact`.
* **Loops**: `licm`, `coiv` / `modiv` / `poly_iv`, `deadloop`, `loop_fill`, `loop_idiom`, `peel`, `unroll`, `runroll`, `loop_unswitch`, `rotate`, `countdown`, `promote`, `loop_loads`, `carry_store`, `range_version`, `bump`, `append_copy`, `rewalk`, `guarded_args`, `merge_steps`.
* **Vectorization**: `byte_pred` (byte predicate flattening), `loop_vectorize` (128/256-bit SIMD + widening reductions + alias/invariant guards; wasm32 with `+simd128` via `wasm_simd_ok`), `slp`, `slp_pairs`, `carry_lanes`.
* **Code layout & sinking**: `hoist`, `sink`, `branch_dup`, `merge_ends`, `merge_tails`, `tail_dup`, `addr_sink`, `chain_resumes`, `return_const_sink`.

## Environment Variables

* `FORGE_VERIFY_EACH_PASS=1`: verify IR and check aliased operands after every pass.
* `FORGE_OPT_DISABLE=p1,p2`: skip named passes (bisecting).
* `FORGE_PRINT_AFTER=pass|inline|all`, `FORGE_PRINT_FUNC=substr`: dump IR after passes.
* `FORGE_OPT_TIME=1`: print per-pass and module-phase timings.
* `FORGE_VECTORIZE=0`, `FORGE_NO_V512=1`: disable vectorizers or 512-bit EVEX lowering.
* `FORGE_NO_ICF=1`, `FORGE_NO_CONST_MERGE=1`, `FORGE_NO_LIFETIMES=1`, `FORGE_NO_SHRINK_WRAP=1`, `FORGE_NO_LATCH_WEIGHT=1`, `FORGE_OPT_DEAD_FUNCTIONS=1`: cross-crate / compatibility controls.
* `FORGE_INLINE_THRESHOLD=N`, `FORGE_UNWIND_CALL_COST=N`, `FORGE_IR_ROUNDTRIP_MID=1`: tuning and mid-pipeline IR roundtrip checking.
* `FORGE_FUZZ_SEEDS`, `FORGE_FUZZ_START`, `FORGE_FUZZ_SEQ`: differential fuzzer controls.
