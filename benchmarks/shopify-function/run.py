#!/usr/bin/env python3
"""Shopify Function benchmark: Forge vs LLVM on wasm32-wasip1.

Builds the discount function in src/ with both backends across several
profiles, checks every build prints byte-identical JSON on 3/50/200-line
carts, then reports size (vs Shopify's 256 KB limit), gzip -9 size, code
section stats, executed instructions (vs Shopify's 11M limit) and rebuild
times as a Markdown table.

Usage: python3 benchmarks/shopify-function/run.py [--forge PATH] [--toolchain NAME]
"""
import argparse
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = "wasm32-wasip1"
SIZE_LIMIT = 256 * 1024
INSTR_LIMIT = 11_000_000
CART_SIZES = (3, 50, 200)

# name -> cargo profile overrides
PROFILES = {
    "O3": {"OPT_LEVEL": "3", "LTO": "false"},
    "O3+LTO": {"OPT_LEVEL": "3", "LTO": "fat"},
    "Os+LTO": {"OPT_LEVEL": "s", "LTO": "fat"},
    "Oz": {"OPT_LEVEL": "z", "LTO": "false"},
    "Oz+LTO": {"OPT_LEVEL": "z", "LTO": "fat"},
}
# Forge only: std, core and alloc compiled by Forge too (FORGE_BUILD_STD=1,
# `-Zbuild-std=std,panic_abort`), so the whole-program step sees them.
STD_PROFILES = {"O3+LTO+std": "O3+LTO", "Oz+LTO+std": "Oz+LTO"}

CONFIG = {
    "tiers": [
        {"minQty": 2, "percentBp": 500},
        {"minQty": 5, "percentBp": 1000},
        {"minQty": 10, "percentBp": 1500},
        {"minQty": 25, "percentBp": 2000},
    ],
    "vipTag": "vip",
    "vipBonusBp": 200,
    "excludedTags": ["gift-card", "final-sale"],
    "maxDiscountCents": 50000,
}
VENDORS = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark"]
TAGS = ["summer", "new", "gift-card", "final-sale", "bundle", "eco", "limited"]


def make_cart(n: int) -> str:
    """Deterministic Shopify-shaped function input with n cart lines."""
    rng = random.Random(n)
    lines = []
    for i in range(n):
        pid = 1000 + i
        lines.append({
            "id": f"gid://shopify/CartLine/{i + 1}",
            "quantity": rng.choice([1, 1, 2, 3, 5, 7, 10, 12, 25, 30]),
            "cost": {"amountPerQuantity": {"amount": f"{rng.randint(99, 49999) / 100:.2f}", "currencyCode": "USD"}},
            "merchandise": {
                "__typename": "ProductVariant",
                "id": f"gid://shopify/ProductVariant/{pid}",
                "product": {
                    "id": f"gid://shopify/Product/{pid}",
                    "vendor": rng.choice(VENDORS),
                    "tags": rng.sample(TAGS, rng.randint(0, 3)),
                },
            },
        })
    return json.dumps({
        "cart": {
            "lines": lines,
            "buyerIdentity": {"customer": {"hasTags": [
                {"tag": "vip", "hasTag": n % 2 == 1},
                {"tag": "wholesale", "hasTag": False},
            ]}},
        },
        "discount": {"metafield": {"value": json.dumps(CONFIG)}},
    })


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def find_forge(arg):
    for c in [arg, shutil.which("forge"), str(Path.home() / ".forge/bin/forge")]:
        if c and Path(c).exists():
            return c
    sys.exit("forge not found: run `forge setup` or pass --forge PATH")


def build(tool, toolchain, prof, target_dir, touch=False):
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTFLAGS", "CARGO_TARGET_DIR", "RUSTC_WRAPPER")}
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if prof in STD_PROFILES:
        prof = STD_PROFILES[prof]
        env["FORGE_BUILD_STD"] = "1"
    for k, v in PROFILES[prof].items():
        env[f"CARGO_PROFILE_RELEASE_{k}"] = v
    if tool == "llvm":
        cmd = ["cargo", f"+{toolchain}", "build"]
    else:
        cmd = [tool, "build"]
    cmd += ["--release", "--target", TARGET, "--manifest-path", str(HERE / "Cargo.toml"), "--quiet"]
    if touch:
        os.utime(HERE / "src/main.rs")
    t = time.perf_counter()
    run(cmd, env=env)
    return time.perf_counter() - t, target_dir / TARGET / "release/shopify-function-bench.wasm"


def code_stats(wasm: Path):
    """(code section bytes, static instructions, locals) via wasm-tools, else None."""
    if not shutil.which("wasm-tools"):
        return None
    out = subprocess.run(["wasm-tools", "objdump", str(wasm)], capture_output=True, text=True).stdout
    m = re.search(r"code\s*\|\s*0x[0-9a-f]+\s*-\s*0x[0-9a-f]+\s*\|\s*(\d+) bytes", out)
    code = int(m.group(1)) if m else None
    dis = subprocess.run(["wasm-tools", "print", str(wasm)], capture_output=True, text=True).stdout
    instrs = locals_ = 0
    in_func = False
    for line in dis.splitlines():
        s = line.strip()
        if s.startswith("(func "):
            in_func = True
            continue
        if not in_func or not s:
            continue
        if s.startswith("(local "):
            locals_ += len(re.findall(r"\b[if](32|64)\b|\bv128\b|\b\w+ref\b", s))
        elif s.startswith("(") and not s.startswith("(;"):
            in_func = False
        elif s != ")" and not s.startswith(";;"):
            instrs += 1
    return code, instrs, locals_


class Runner:
    """Runs a wasm with stdin, returns (stdout, executed instructions or None)."""

    def __init__(self):
        self.fr = shutil.which("function-runner")
        self.wt = shutil.which("wasmtime")
        try:
            import wasmtime  # noqa: F401
            self.py = True
        except ImportError:
            self.py = False
        if not (self.fr or self.wt or self.py):
            sys.exit("need function-runner, wasmtime, or `pip install wasmtime` to run the wasm")
        self.name = "function-runner" if self.fr else "python-wasmtime" if self.py else "wasmtime (no fuel)"

    def __call__(self, wasm: Path, payload: str):
        if self.fr:
            p = run([self.fr, "-f", str(wasm), "--json"], input=payload, capture_output=True, text=True)
            r = json.loads(p.stdout)
            return json.dumps(r["output"], sort_keys=True), r.get("instructions")
        if self.py:
            return self._py(wasm, payload)
        p = run([self.wt, "run", str(wasm)], input=payload, capture_output=True, text=True)
        return json.dumps(json.loads(p.stdout), sort_keys=True), None

    def _py(self, wasm, payload):
        import wasmtime as w
        cfg = w.Config()
        cfg.consume_fuel = True
        eng = w.Engine(cfg)
        store = w.Store(eng)
        start = 1 << 62
        store.set_fuel(start)
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d, "in"), Path(d, "out")
            inp.write_text(payload)
            wasi = w.WasiConfig()
            wasi.stdin_file = str(inp)
            wasi.stdout_file = str(out)
            store.set_wasi(wasi)
            linker = w.Linker(eng)
            linker.define_wasi()
            inst = linker.instantiate(store, w.Module.from_file(eng, str(wasm)))
            try:
                inst.exports(store)["_start"](store)
            except w.ExitTrap as e:
                if e.code != 0:
                    raise
            return json.dumps(json.loads(out.read_text()), sort_keys=True), start - store.get_fuel()


def fmt_kb(n):
    return f"{n / 1024:.1f} KB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forge", help="path to the forge CLI (default: PATH, then ~/.forge/bin/forge)")
    ap.add_argument("--toolchain", default="nightly-2026-11-13", help="rustup toolchain for the LLVM builds")
    ap.add_argument("--profiles", default=",".join(PROFILES),
                    help=f"comma-separated profiles (also, Forge only: {', '.join(STD_PROFILES)})")
    ap.add_argument("--keep", action="store_true", help="keep the temp build dir")
    a = ap.parse_args()
    forge = find_forge(a.forge)
    runner = Runner()
    sysroot = run(["rustc", f"+{a.toolchain}", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
    if not (Path(sysroot) / "lib" / "rustlib" / TARGET).is_dir():
        run(["rustup", "target", "add", TARGET, "--toolchain", a.toolchain], capture_output=True)
    carts = {n: make_cart(n) for n in CART_SIZES}

    tmp = Path(tempfile.mkdtemp(prefix="forge-shopify-bench-"))
    rows, outputs = [], {}
    try:
        for prof in a.profiles.split(","):
            for tool, label in (("llvm", "LLVM"), (forge, "Forge")):
                if tool == "llvm" and prof in STD_PROFILES:
                    continue
                td = tmp / f"{label}-{prof}".replace("+", "_")
                print(f"building {label} {prof} ...", file=sys.stderr)
                clean_t, wasm = build(tool, a.toolchain, prof, td)
                incr_t, wasm = build(tool, a.toolchain, prof, td, touch=True)
                data = wasm.read_bytes()
                row = {"backend": label, "profile": prof, "size": len(data),
                       "gz": len(gzip.compress(data, 9)), "stats": code_stats(wasm),
                       "clean": clean_t, "incr": incr_t, "instr": {}}
                for n, payload in carts.items():
                    out, instr = runner(wasm, payload)
                    outputs.setdefault(n, {})[f"{label} {prof}"] = out
                    row["instr"][n] = instr
                rows.append(row)
    finally:
        if a.keep:
            print(f"build dir kept: {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    ok = all(len(set(v.values())) == 1 for v in outputs.values())
    print(f"## Shopify Function: Forge vs LLVM ({TARGET})\n")
    print(f"Runner: {runner.name}. Output identical across all builds on {'/'.join(map(str, CART_SIZES))}-line carts: "
          f"**{'yes' if ok else 'NO'}**\n")
    hdr = ["Backend", "Profile", "Size", "% of 256 KB", "gzip -9", "Code", "Instrs", "Locals"]
    hdr += [f"Exec {n}L" for n in CART_SIZES] + ["Clean build", "Incr. build"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        st = r["stats"] or ("n/a",) * 3
        cells = [r["backend"], r["profile"], fmt_kb(r["size"]), f"{100 * r['size'] / SIZE_LIMIT:.0f}%",
                 fmt_kb(r["gz"]), fmt_kb(st[0]) if isinstance(st[0], int) else "n/a", str(st[1]), str(st[2])]
        for n in CART_SIZES:
            i = r["instr"][n]
            cells.append("n/a" if i is None else f"{i:,}{' (!)' if i > INSTR_LIMIT else ''}")
        cells += [f"{r['clean']:.2f}s", f"{r['incr']:.2f}s"]
        print("| " + " | ".join(cells) + " |")
    print(f"\nLimits: {SIZE_LIMIT // 1024} KB module size, {INSTR_LIMIT:,} executed instructions (`(!)` = over).")
    if not ok:
        for n, v in outputs.items():
            if len(set(v.values())) > 1:
                print(f"\nMismatch on {n}-line cart:", file=sys.stderr)
                for k, o in v.items():
                    print(f"  {k}: {o[:200]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
