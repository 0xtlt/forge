#!/usr/bin/env python3
"""Random Rust programs, LLVM vs Forge (a small csmith for rustc backends).

Each seed makes one program free of undefined behaviour and panics:
wrapping/checked/saturating arithmetic on every integer width (i128 too),
shifts and rotates by run-time amounts, casts between widths and to and
from floats, nested loops with break/continue, `match`es over computed
values, arrays indexed modulo their length, structs by value, closures, and
calls between the generated functions. Every function folds what it
computes into a hash that `main` prints for several inputs. The program is
built by LLVM (-Copt-level=2, the reference) and by Forge at each level;
the outputs must be identical.

  tests/torture_gen.py --seeds 0:200                  # Forge O0..O3 on aarch64
  tests/torture_gen.py --seeds 0:50 --target x86_64-apple-darwin
  tests/torture_gen.py --seed 17 --print              # the program of one seed
Failing programs are kept in target-tests/torture-gen/fail-<seed>.rs.
"""

import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The plugin links against the pinned nightly's rustc.
TOOLCHAIN = next(l.split('"')[1] for l in (ROOT / "rust-toolchain.toml").read_text().splitlines() if l.startswith("channel"))
RUN_TIMEOUT = 30
RUSTC = [str(Path.home() / ".cargo/bin/rustc"), f"+{TOOLCHAIN}", "--edition=2021", "-Cdebuginfo=0", "-Coverflow-checks=on"]

INTS = ["u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "u128", "i128", "usize", "isize"]
BITS = {"u8": 8, "i8": 8, "u16": 16, "i16": 16, "u32": 32, "i32": 32, "u64": 64, "i64": 64, "u128": 128, "i128": 128, "usize": 64, "isize": 64}
FLOATS = ["f32", "f64"]


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.funcs = []  # (name, [param types], ret type)
        self.n = 0

    def fresh(self, p="v"):
        self.n += 1
        return f"{p}{self.n}"

    def lit(self, t):
        r = self.r
        if t in FLOATS:
            return r.choice(["0.0", "-0.0", "1.5", "-2.25", "1e10", "-3e-5", "255.75", "65536.5", "-129.5", "4294967296.0", f"{r.uniform(-1e6, 1e6):.3f}"]) + f"_{t}"
        b = BITS[t]
        signed = t.startswith("i")
        c = r.random()
        if c < 0.3:
            v = r.choice([0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127])
        elif c < 0.5:
            v = (1 << (b - 1)) - 1 if signed else (1 << b) - 1
        elif c < 0.6 and signed:
            return f"{t}::MIN"
        else:
            v = r.getrandbits(b)
            if signed and v >= 1 << (b - 1):
                return f"({v - (1 << b)}{t})"
        return f"{v}{t}"

    def expr(self, t, env, d=0):
        """An expression of type `t` over the variables of `env` (name -> type)."""
        r = self.r
        same = [v for v, vt in env.items() if vt == t]
        if d > 3 or r.random() < 0.25:
            if same and r.random() < 0.75:
                return r.choice(same)
            if env and r.random() < 0.5:
                v, vt = r.choice(list(env.items()))
                return f"({v} as {t})"
            return self.lit(t)
        if t in FLOATS:
            a, b = self.expr(t, env, d + 1), self.expr(t, env, d + 1)
            k = r.randrange(9)
            if k == 0:
                return f"({a} + {b})"
            if k == 1:
                return f"({a} * {b})"
            if k == 2:
                return f"({a} - {b})"
            if k == 3:
                return f"({a} / {b})"
            if k == 4:
                return f"{a}.max({b}).abs()"
            if k == 5:
                return f"({a}).floor()"
            if k == 6:
                it = r.choice(INTS)
                return f"({self.expr(it, env, d + 1)} as {t})"
            if k == 7:
                return f"(if {self.cond(env, d + 1)} {{ {a} }} else {{ {b} }})"
            return f"({a}).mul_add({b}, 0.5)"
        a = self.expr(t, env, d + 1)
        k = r.randrange(24)
        if k < 3:
            op = ["wrapping_add", "wrapping_sub", "wrapping_mul"][k]
            return f"{a}.{op}({self.expr(t, env, d + 1)})"
        if k < 6:
            op = ["&", "|", "^"][k - 3]
            return f"({a} {op} {self.expr(t, env, d + 1)})"
        if k == 6:
            return f"{a}.wrapping_shl({self.expr('u32', env, d + 1)})"
        if k == 7:
            return f"{a}.wrapping_shr({self.expr('u32', env, d + 1)})"
        if k == 8:
            return f"{a}.rotate_left({self.expr('u32', env, d + 1)})"
        if k == 9:
            op = r.choice(["checked_div", "checked_rem", "checked_div_euclid", "checked_rem_euclid"])
            return f"{a}.{op}({self.expr(t, env, d + 1)}).unwrap_or({self.lit(t)})"
        if k == 10:
            op = r.choice(["saturating_add", "saturating_sub", "saturating_mul", "min", "max"])
            return f"{a}.{op}({self.expr(t, env, d + 1)})"
        if k == 11:
            op = r.choice(["leading_zeros", "trailing_zeros", "count_ones"])
            return f"({a}.{op}() as {t})"
        if k == 12:
            op = r.choice(["swap_bytes", "reverse_bits", "wrapping_neg"])
            return f"{a}.{op}()"
        if k == 13:
            return f"(if {self.cond(env, d + 1)} {{ {a} }} else {{ {self.expr(t, env, d + 1)} }})"
        if k == 14:
            src = r.choice(INTS)
            return f"({self.expr(src, env, d + 1)} as {t})"
        if k == 15:
            ft = r.choice(FLOATS)
            return f"({self.expr(ft, env, d + 1)} as {t})"
        if k == 16:
            # A computed match.
            m = r.randrange(2, 9)
            arms = []
            vals = sorted(r.sample(range(-4, 12), m))
            for v in vals:
                if t.startswith("u") and v < 0:
                    continue
                if v >= (1 << (BITS[t] - 1)) - 1:
                    continue
                arms.append(f"{v} => {self.expr(t, env, d + 2)},")
            return f"(match {a} {{ {' '.join(arms)} _ => {self.expr(t, env, d + 2)} }})"
        if k == 17:
            return f"(({a}).abs_diff({self.expr(t, env, d + 1)}) as {t})"
        if k == 18:
            op = r.choice(["overflowing_add", "overflowing_mul", "overflowing_sub"])
            v = self.fresh("o")
            return f"({{ let ({v}, f) = {a}.{op}({self.expr(t, env, d + 1)}); if f {{ {v} ^ 1 }} else {{ {v} }} }})"
        if k == 19 and self.funcs:
            name, params, ret = r.choice(self.funcs)
            args = ", ".join(self.expr(p, env, d + 2) for p in params)
            return f"({name}({args}) as {t})"
        if k == 20:
            return f"({self.cond(env, d + 1)} as {t})"
        if k == 21 and t.startswith("i"):
            return f"{a}.wrapping_abs()"
        if k == 22:
            return f"{a}.unbounded_shr({self.expr('u32', env, d + 1)})"
        return a

    def cond(self, env, d):
        r = self.r
        t = r.choice(INTS + FLOATS)
        a, b = self.expr(t, env, d + 1), self.expr(t, env, d + 1)
        op = r.choice(["<", "<=", "==", "!=", ">", ">="])
        c = f"({a} {op} {b})"
        if r.random() < 0.2:
            c = f"({c} {r.choice(['&&', '||'])} {self.cond(env, d + 2)})"
        return c

    def block(self, env, depth, ind, loop):
        r = self.r
        out = []
        env = dict(env)
        for _ in range(r.randrange(2, 7)):
            k = r.randrange(10)
            p = "    " * ind
            if k < 3 or not env:
                t = r.choice(INTS + FLOATS)
                v = self.fresh()
                out.append(f"{p}let mut {v}: {t} = {self.expr(t, env)};")
                env[v] = t
            elif k < 5:
                v, t = r.choice(list(env.items()))
                out.append(f"{p}{v} = {self.expr(t, env)};")
            elif k == 5:
                v, t = r.choice(list(env.items()))
                out.append(f"{p}h = mix(h, {v} as u64 ^ ({v} as u128 >> 64) as u64);" if t not in FLOATS else f"{p}h = mix(h, fbits({v} as f64));")
            elif k == 6 and depth < 3:
                out.append(f"{p}if {self.cond(env, 1)} {{")
                out += self.block(env, depth + 1, ind + 1, loop)
                out.append(f"{p}}} else {{")
                out += self.block(env, depth + 1, ind + 1, loop)
                out.append(f"{p}}}")
            elif k == 7 and depth < 3:
                i = self.fresh("i")
                n = r.randrange(0, 16)
                lbl = self.fresh("'l")
                out.append(f"{p}{lbl}: for {i} in 0..{n}u32 {{")
                out.append(f"{p}    let mut {i} = {i};")
                inner = dict(env)
                inner[i] = "u32"
                out += self.block(inner, depth + 1, ind + 1, lbl)
                if r.random() < 0.5:
                    out.append(f"{p}    if {self.cond(inner, 2)} {{ break {lbl}; }}")
                if r.random() < 0.3:
                    out.append(f"{p}    if {self.cond(inner, 2)} {{ continue {lbl}; }}")
                out.append(f"{p}}}")
            elif k == 8 and depth < 3:
                # An array indexed by computed values.
                t = r.choice(INTS)
                a = self.fresh("arr")
                n = r.randrange(1, 12)
                out.append(f"{p}let mut {a} = [{', '.join(self.lit(t) for _ in range(n))}];")
                ix = self.expr("usize", env)
                out.append(f"{p}{a}[({ix}) % {n}] = {self.expr(t, env)};")
                out.append(f"{p}for x in {a}.iter() {{ h = mix(h, *x as u64); }}")
                v = self.fresh()
                out.append(f"{p}let mut {v}: {t} = {a}[({self.expr('usize', env)}) % {n}];")
                env[v] = t
            elif k == 9 and loop and r.random() < 0.5:
                out.append(f"{p}if {self.cond(env, 2)} {{ {r.choice(['break', 'continue'])} {loop}; }}")
        return out

    def function(self, idx):
        r = self.r
        params = [r.choice(INTS + FLOATS) for _ in range(r.randrange(1, 5))]
        ret = r.choice(INTS)
        env = {f"p{k}": t for k, t in enumerate(params)}
        body = self.block(env, 0, 1, None)
        name = f"f{idx}"
        sig = ", ".join(f"mut p{k}: {t}" for k, t in enumerate(params))
        inline = r.choice(["#[inline(never)]", "#[inline(never)]", "#[inline]", ""])
        text = [f"{inline}\n#[allow(unused_mut, unused_variables, unused_assignments, unused_parens, unreachable_code, unused_labels, unused_braces)]\nfn {name}({sig}) -> {ret} {{", "    let mut h: u64 = 0xcbf29ce484222325;"]
        text += body
        envs = list(env.items())
        text.append(f"    h = mix(h, p0 as u64);" if params[0] not in FLOATS else "    h = mix(h, fbits(p0 as f64));")
        text.append(f"    h as {ret} ^ ({self.expr(ret, env)})")
        text.append("}")
        self.funcs.append((name, params, ret))
        return "\n".join(text)

    def program(self):
        r = self.r
        fs = [self.function(i) for i in range(r.randrange(3, 7))]
        out = [
            "#![allow(unused_parens, overflowing_literals, unused_braces)]",
            "use std::hint::black_box as bb;",
            "#[inline(always)] fn mix(h: u64, v: u64) -> u64 { (h ^ v).wrapping_mul(0x100000001b3).rotate_left(5) }",
            "#[inline(always)] fn fbits(x: f64) -> u64 { if x.is_nan() { 7 } else { (x + 0.0).to_bits() } }",
        ]
        out += fs
        out.append("fn main() {")
        for name, params, ret in self.funcs:
            for _ in range(4):
                args = ", ".join(f"bb({self.lit(p)})" for p in params)
                out.append(f"    println!(\"{name} {{:x}}\", {name}({args}) as u128);")
        out.append("}")
        return "\n".join(out) + "\n"


def run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def run_exe(exe):
    """Runs a generated program; None when it takes too long. Calls inside
    nested loops can make a program that LLVM's -O2 reduces to nothing
    run for minutes unoptimized (LLVM's own -O0 build too)."""
    try:
        return run([str(exe)], timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None


def check(seed, args, out):
    src = out / f"g{seed}.rs"
    src.write_text(Gen(seed).program())
    tgt = ["--target", args.target] if args.target else []
    ref = out / f"g{seed}-llvm"
    p = run(RUSTC + tgt + ["-Copt-level=2", str(src), "-o", str(ref)])
    if p.returncode != 0:
        return f"seed {seed}: generator made a program LLVM rejects\n{p.stderr[-2000:]}"
    want = run_exe(ref)
    if want is None:
        src.unlink(missing_ok=True)
        ref.unlink(missing_ok=True)
        return ""
    problems = []
    for opt in args.opts.split():
        exe = out / f"g{seed}-forge{opt}"
        p = run(RUSTC + tgt + [f"-Zcodegen-backend={args.plugin}", f"-Copt-level={opt}", str(src), "-o", str(exe)])
        if p.returncode != 0:
            problems.append(f"seed {seed} O{opt}: Forge build failed\n{p.stderr[-1500:]}")
            continue
        got = run_exe(exe)
        if got is None:
            if opt == "0":
                print(f"seed {seed} O{opt}: skipped, runs longer than {RUN_TIMEOUT} s", flush=True)
            else:
                problems.append(f"seed {seed} O{opt}: Forge binary timed out after {RUN_TIMEOUT} s (possible infinite-loop miscompile)")
            exe.unlink(missing_ok=True)
            continue
        if (got.stdout, got.returncode) != (want.stdout, want.returncode):
            diff = [f"  llvm {a!r}\n  forge {b!r}" for a, b in zip(want.stdout.splitlines(), got.stdout.splitlines()) if a != b][:3]
            problems.append(f"seed {seed} O{opt}: output differs (exit {want.returncode} vs {got.returncode})\n" + "\n".join(diff) + got.stderr[-500:])
        exe.unlink(missing_ok=True)
    if problems:
        (out / f"fail-{seed}.rs").write_text(src.read_text())
    src.unlink(missing_ok=True)
    ref.unlink(missing_ok=True)
    return "\n".join(problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:100", help="first:end")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--opts", default="0 1 2 3")
    ap.add_argument("--target", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--plugin", default=str(ROOT / "target-plugin/release/librustc_codegen_forge.dylib"))
    args = ap.parse_args()
    if args.seed is not None and args.print:
        sys.stdout.write(Gen(args.seed).program())
        return 0
    a, b = (args.seed, args.seed + 1) if args.seed is not None else map(int, args.seeds.split(":"))
    out = ROOT / "target-tests" / ("torture-gen" + (f"-{args.target}" if args.target else ""))
    out.mkdir(parents=True, exist_ok=True)
    fails = 0
    with ThreadPoolExecutor(args.jobs) as ex:
        for seed, res in zip(range(a, b), ex.map(lambda s: check(s, args, out), range(a, b))):
            if res:
                fails += 1
                print(res, flush=True)
    print(f"{b - a} programs, {fails} failing")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
