#!/usr/bin/env python3
"""Crate corpus: popular crates from the local cargo registry, built with LLVM
and with the Forge backend, outputs compared.

Two kinds of entries:

* cases/<name>.rs   a small program calling the main API of one or more
                    crates. Its first lines list the dependencies:
                        //! deps: serde = { version = "1", features = ["derive"] }
                        //! deps: serde_json = "1"
                    Both builds run; stdout and the exit status must match.
* sweep.txt         one crate per line (`name` or `name = <toml value>`):
                    a program that only depends on the crate. This checks
                    that Forge can compile the whole crate (every
                    non-generic function, its build script and proc macros).

Everything is built offline, in release mode with panic=abort, in one target
dir per backend. With --fetch, each entry is first resolved against the
registry (newest versions allowed by its requirements, a fresh Cargo.lock) and
downloaded; both backends then build that same lockfile offline. Without
--host-llvm the Forge build also compiles build scripts and proc macros with
Forge (they then run inside cargo and rustc).

usage: tests/corpus/run.py [--sweep] [--cases] [--fetch] [--host-llvm] [--keep] [-j N] [name ...]
  default: cases and sweep; names select entries of either kind.
environment: PLUGIN (Forge backend dylib), OUT (work dir, default target-corpus),
  SWEEP (another crate list in place of sweep.txt), TOOLCHAIN (rustup
  toolchain the backend was built for, default nightly)

Result per entry: ok | COMPILE (Forge cannot build it) | MISMATCH (output
differs) | skip (not fetched, or LLVM cannot build it either: not in the
registry cache, or a broken case). Exit status 1 if any entry is COMPILE or
MISMATCH. The table is also written to $OUT/report.md, build logs to
$OUT/logs/.
"""

import concurrent.futures
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "tests", "corpus")
OUT = os.environ.get("OUT", os.path.join(ROOT, "target-corpus"))
DYLIB = "librustc_codegen_forge." + ("dylib" if sys.platform == "darwin" else "so")
PLUGIN = os.environ.get("PLUGIN", os.path.join(ROOT, "target-plugin", "release", DYLIB))
TOOLCHAIN = "+" + os.environ.get("TOOLCHAIN", "nightly")
CARGO = [os.path.expanduser("~/.cargo/bin/cargo"), TOOLCHAIN]
HOST = subprocess.run([os.path.expanduser("~/.cargo/bin/rustc"), TOOLCHAIN, "-vV"], capture_output=True, text=True).stdout
HOST = re.search(r"host: (\S+)", HOST).group(1)

MANIFEST = """[package]
name = "{pkg}"
version = "0.0.0"
edition = "2021"

[workspace]

[dependencies]
{deps}

[profile.release]
panic = "abort"
debug = false
"""


def entries(want_cases, want_sweep, names):
    out = []
    if want_cases:
        for f in sorted(os.listdir(os.path.join(HERE, "cases"))):
            if not f.endswith(".rs"):
                continue
            src = open(os.path.join(HERE, "cases", f)).read()
            deps = re.findall(r"^//! deps: (.+)$", src, re.M)
            out.append(("case", f[:-3], "\n".join(deps), src))
    if want_sweep:
        for line in open(os.environ.get("SWEEP", os.path.join(HERE, "sweep.txt"))):
            line = line.split("#")[0].strip()
            if not line:
                continue
            name, _, spec = line.partition("=")
            name, spec = name.strip(), spec.strip() or '"*"'
            out.append(("sweep", name, f"{name} = {spec}", 'fn main() {\n    println!("ok");\n}\n'))
    if names:
        out = [e for e in out if e[1] in names]
    return out


def build(pkg_dir, backend, host_llvm, jobs):
    env = dict(os.environ)
    env.pop("RUSTC_WRAPPER", None)
    cmd = CARGO + ["build", "--release", "--offline", "-q", "-j", str(jobs), "--target-dir", os.path.join(OUT, backend)]
    if host_llvm:
        cmd += ["--target", HOST]
    if backend == "forge":
        env["RUSTFLAGS"] = f"-Zcodegen-backend={PLUGIN}"
    else:
        env.pop("RUSTFLAGS", None)
    r = subprocess.run(cmd, cwd=pkg_dir, env=env, capture_output=True, text=True)
    return r.returncode, r.stderr


def fetch(pkg_dir):
    """Resolve and download the entry's dependencies: a fresh lockfile."""
    lock = os.path.join(pkg_dir, "Cargo.lock")
    if os.path.exists(lock):
        os.remove(lock)
    env = dict(os.environ)
    env.pop("RUSTC_WRAPPER", None)
    r = subprocess.run(CARGO + ["fetch", "-q"], cwd=pkg_dir, env=env, capture_output=True, text=True)
    return r.returncode, r.stderr


def locked_version(pkg_dir, name):
    """The version of `name` in the entry's Cargo.lock, or None."""
    try:
        lock = open(os.path.join(pkg_dir, "Cargo.lock")).read()
    except OSError:
        return None
    m = re.search(r'^name = "' + re.escape(name) + r'"\nversion = "([^"]+)"', lock, re.M)
    return m.group(1) if m else None


def first_error(log):
    """The first error that is not cargo's summary, on one line."""
    lines = log.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("error") and "could not compile" not in l and "aborting due to" not in l:
            where = next((x.strip() for x in lines[i + 1 : i + 3] if x.strip().startswith("-->")), "")
            where = re.sub(r"^--> .*/registry/src/[^/]+/", "", where)
            return (l + ("  [" + where + "]" if where else ""))[:230]
    for l in lines:
        if "panicked at" in l or "signal:" in l or "SIGSEGV" in l:
            return l[:230]
    return (lines[-1] if lines else "?")[:230]


def run_bin(path):
    try:
        r = subprocess.run([path], capture_output=True, timeout=120, cwd=OUT)
        return r.returncode, r.stdout
    except subprocess.TimeoutExpired:
        return "timeout", b""


def one(entry, host_llvm, jobs, online):
    kind, name, deps, src = entry
    pkg = f"corpus-{name}".replace("_", "-").lower()
    pkg_dir = os.path.join(OUT, "pkgs", name)
    os.makedirs(os.path.join(pkg_dir, "src"), exist_ok=True)
    open(os.path.join(pkg_dir, "Cargo.toml"), "w").write(MANIFEST.format(pkg=pkg, deps=deps))
    open(os.path.join(pkg_dir, "src", "main.rs"), "w").write(src)
    if online:
        rc, log = fetch(pkg_dir)
        if rc != 0:
            open(os.path.join(OUT, "logs", f"{name}.fetch.log"), "w").write(log)
            return (kind, name, "skip", "fetch: " + first_error(log))
    res = {}
    for backend in ("llvm", "forge"):
        rc, log = build(pkg_dir, backend, host_llvm, jobs)
        open(os.path.join(OUT, "logs", f"{name}.{backend}.log"), "w").write(log)
        res[backend] = (rc, log)
        # Cargo.lock exists from here on: --fetch wrote it, or the first build.
        version = locked_version(pkg_dir, name) if kind == "sweep" else None
        label = f"{name}@{version}" if version else name
        if backend == "llvm" and rc != 0:
            return (kind, label, "skip", first_error(log))
    if res["forge"][0] != 0:
        return (kind, label, "COMPILE", first_error(res["forge"][1]))
    sub = os.path.join("release") if not host_llvm else os.path.join(HOST, "release")
    a = run_bin(os.path.join(OUT, "llvm", sub, pkg))
    b = run_bin(os.path.join(OUT, "forge", sub, pkg))
    if a != b:
        open(os.path.join(OUT, "logs", f"{name}.llvm.out"), "wb").write(a[1])
        open(os.path.join(OUT, "logs", f"{name}.forge.out"), "wb").write(b[1])
        return (kind, label, "MISMATCH", f"exit {a[0]} vs {b[0]}, stdout {len(a[1])} vs {len(b[1])} bytes (logs/{name}.*.out)")
    return (kind, label, "ok", f"{len(a[1])} bytes of output, exit {a[0]}" if kind == "case" else "")


def main():
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    jobs = os.cpu_count() or 4
    if "-j" in args:
        i = args.index("-j")
        jobs = int(args[i + 1])
        del args[i : i + 2]
    names = [a for a in args if not a.startswith("-")]
    both = not ({"--sweep", "--cases"} & flags)
    todo = entries(both or "--cases" in flags, both or "--sweep" in flags, names)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    host_llvm = "--host-llvm" in flags
    online = "--fetch" in flags
    results = []
    # Two entries at a time: cargo already builds each one's crates in parallel.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for r in ex.map(lambda e: one(e, host_llvm, max(2, jobs // 2), online), todo):
            results.append(r)
            print(f"{r[0]:5} {r[1]:32} {r[2]:8} {r[3]}", flush=True)
    count = lambda s: sum(1 for r in results if r[2] == s)
    tested = len(results) - count("skip")
    summary = (
        f"{count('ok')}/{tested} ok, {count('COMPILE')} cannot compile, {count('MISMATCH')} output mismatch"
        f" ({count('skip')} skipped: not fetched, or LLVM cannot build them here)"
    )
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(f"# Forge crate corpus\n\n{summary}\n\n| kind | entry | result | detail |\n|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3].replace('|', '/')} |\n")
    print(summary)
    if "--keep" not in flags:
        for d in ("llvm", "forge", "pkgs"):
            shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)
    sys.exit(1 if count("COMPILE") or count("MISMATCH") else 0)


if __name__ == "__main__":
    main()
