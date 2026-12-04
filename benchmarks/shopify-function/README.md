# Shopify Function benchmark

A realistic Shopify Discount Function (volume tiers in integer cents, VIP bonus, excluded tags, order-wide cap; JSON on stdin, JSON on stdout over WASI), compiled to `wasm32-wasip1` by LLVM and by Forge.

## Run

```sh
python3 benchmarks/shopify-function/run.py
```

Options: `--forge PATH` (default: `forge` on PATH, then `~/.forge/bin/forge`), `--toolchain NAME` (LLVM builds, default `nightly-2026-11-13`), `--profiles O3,Oz+LTO`, `--keep` (keep the build dir).

Two Forge-only profiles, `O3+LTO+std` and `Oz+LTO+std`, build the same with `FORGE_BUILD_STD=1`: `core`, `alloc` and `std` are compiled by Forge too (`-Zbuild-std=std,panic_abort`, needs the `rust-src` component), so the whole-program step sees them. Ask for them by name: `--profiles Oz+LTO,Oz+LTO+std`.

Needs: `rustup`, the `forge` CLI (`forge setup`), and one wasm runner:

1. Shopify [`function-runner`](https://github.com/Shopify/function-runner) on PATH (preferred: reports the same instruction count Shopify enforces), or
2. `pip install wasmtime` (counts Wasmtime fuel), or
3. `wasmtime` on PATH (checks output only, no instruction count).

Optional: [`wasm-tools`](https://github.com/bytecodealliance/wasm-tools) for Code section size, static instructions and locals.

Builds go to a temp directory that is deleted at the end, so nothing is left in the repo.

## What it measures

For each backend (LLVM, Forge) and profile (`O3`, `O3+LTO`, `Os+LTO`, `Oz`, `Oz+LTO`):

| Column | Meaning |
|---|---|
| Size, % of 256 KB | Raw `.wasm` size against Shopify's 256 KB module limit |
| gzip -9 | Compressed size |
| Code, Instrs, Locals | Code section bytes, static instruction count, declared locals (`wasm-tools`) |
| Exec 3L / 50L / 200L | Executed instructions on 3, 50 and 200-line carts, against Shopify's 11M instruction limit |
| Clean / Incr. build | Clean build time, then rebuild after touching `src/main.rs` |

The carts are generated deterministically by `run.py`. Before printing, the script checks that every build prints byte-identical JSON on every cart; any mismatch is printed and the script exits 1.

## Comparing Forge vs LLVM

Read rows in pairs (same profile, LLVM then Forge). Forge is good when its Size and Exec columns stay within a few percent of LLVM's and well under the limits, and the output check says **yes**.
