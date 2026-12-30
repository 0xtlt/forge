#!/usr/bin/env python3
"""Check every timed artifact. Run from the workspace with unpacked upstream sources."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

import paired
from fixtures import HERE, make

APPLE = paired.APPLE
NATIVE = paired.BIN / "forge-cc-native"
CC = shutil.which(paired.CC)
LANES = {"clang": shutil.which("clang"), "native": NATIVE}
if not APPLE:
    LANES = {"gcc": CC, **LANES}
ENV = dict(paired.ENV, TZ="UTC")
SUITE = ("constructs calls literals closure coroutine goto bitwise strings nextvar "
         "events locals pm tpack utf8 vararg").split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rotate(lanes, i):
    names = list(lanes)
    if i < 0:
        return names
    k = i % len(names)
    if (i // len(names)) % 2:
        names.reverse()
    return names[k:] + names[:k]


class Trial:
    def __init__(self, source, tmp, log):
        self.log = log
        self.refs = {}
        self.source = source
        self.lua = sorted((source / "lua-5.4.7/src").glob("*.c"))
        self.tests = source / "lua-5.4.7-tests"
        self.sql = source / "sqlite-amalgamation-3460100"
        self.files = dict(make(tmp), jsmn=HERE / "json.c", kernels=HERE / "kernels.c")
        self.tmp = tmp
        if not APPLE:
            paired.measure = tmp / "measure"
            subprocess.run([CC, "-O2", HERE / "measure.c", "-o", paired.measure], check=True)

    def verify(self, key, result):
        if result[0] != (42 if key == "programs" else 0):
            raise RuntimeError((key, result))
        ref = self.refs.setdefault(key, result)
        if result != ref:
            raise RuntimeError((key, result, ref))
        return digest(result[1])

    def record(self, **fields):
        print(json.dumps(dict(system=platform.system(), timestamp=time.time(), **fields)),
              file=self.log, flush=True)

    def build(self, root, case, level, mode, lane, compiler, i, pos):
        verify = i < 0
        env = dict(ENV, FORGE_HOME=str(root / "store"), TMPDIR=str(root))
        if verify:
            env["FORGE_VERIFY_EACH_PASS"] = "1"
        flags = ["-std=gnu11", f"-O{level}"]
        if lane == "native" and case in ("lua", "sqlite"):
            flags.append("-fsystem-headers")
            if case == "sqlite" and not APPLE:
                flags.append("-mlong-double-64")
        if case == "sqlite":
            flags += ["-DSQLITE_ENABLE_FTS5", "-DLONGDOUBLE_TYPE=double", "-I", self.sql]
        if case == "jsmn":
            flags += ["-I", self.source / "jsmn"]
        exe = root / "app"
        obj = root / "unit.o"
        measurements = []

        def command(args, timed=True):
            result, err, ns, rss = paired.run(args, root, env)
            if result[0]:
                raise RuntimeError((args, result, err))
            if timed:
                measurements.append((ns, rss, err if verify else ""))

        only = mode == "obj"
        if case == "lua":
            if len(self.lua) != 34:
                raise RuntimeError("expected 34 Lua sources")
            flags.append("-DLUA_USE_MACOSX" if APPLE else "-DLUA_USE_LINUX")
            libraries = ["-lm"] if APPLE else ["-lm", "-ldl"]
            command([compiler, *flags, "-c", *self.lua])
            common = sorted(p for p in root.glob("*.o") if p.stem not in ("lua", "luac"))
            if len(common) != 32:
                raise RuntimeError("missing Lua objects")
            for main, out in (("lua.o", exe), ("luac.o", root / "luac")):
                command([CC if only else compiler, root / main, *common, *libraries, "-o", out], not only)
        else:
            src = self.sql / "sqlite3.c" if case == "sqlite" else self.files[case]
            extra = [HERE / "sqlite.c", "-lm"] if case == "sqlite" else []
            if only:
                command([compiler, *flags, "-c", src, "-o", obj])
                command([CC, "-I", self.sql, obj, *extra, "-o", exe], False)
            else:
                command([compiler, *flags, src, *extra, "-o", exe])
        ns = sum(m[0] for m in measurements)
        rss = max(m[1] for m in measurements)
        run_args = [exe]
        if case == "lua":
            run_args.append(HERE / "vm.lua")
        elif case == "kernels":
            run_args += ["matrix", "123"]
        result, err, _, _ = paired.run(run_args, root, env)
        if result[0] and case != "programs":
            raise RuntimeError((run_args, result, err))
        sha = self.verify(case, result)
        tests = {}
        if case == "lua":
            bytecode = root / "vm.luac"
            command([root / "luac", "-o", bytecode, HERE / "vm.lua"], False)
            self.verify(case, paired.run([exe, bytecode], root, env)[0])
            if verify:
                for script in SUITE:
                    r = subprocess.run([exe, "-e", "_port=true;_soft=true;math.randomseed(7,11)", script + ".lua"],
                                       cwd=self.tests, env=env, capture_output=True, timeout=30)
                    if r.returncode:
                        raise RuntimeError((lane, level, script, r.stderr, r.stdout))
                    tests[script] = self.verify(script, (r.returncode, r.stdout))
        self.record(case=case, mode=mode, lane=lane, round=i, position=pos, level=level,
                    ns=ns, rss=rss, exit=result[0], sha256=sha, tests=tests,
                    stdout=result[1].decode() if verify else None, phases=measurements)
        return exe

    def builds(self, case, rounds, levels, modes, lanes):
        for level in levels:
            for mode in modes:
                for i in range(-1, rounds):
                    for pos, lane in enumerate(rotate(lanes, i)):
                        with tempfile.TemporaryDirectory(dir=self.tmp) as d, contextlib.chdir(d):
                            self.build(Path(d), case, level, mode, lane, lanes[lane], i, pos)

    def runtimes(self, case, rounds, lanes):
        bins = {}
        for pos, (lane, compiler) in enumerate(lanes.items()):
            root = self.tmp / (case + "-" + lane)
            root.mkdir()
            with contextlib.chdir(root):
                bins[lane] = self.build(root, case, 3, "runtime-build", lane, compiler, -1, pos)
        keys = ["crc32", "runs", "matrix"] if case == "kernels" else [case]
        for key in keys:
            args = [key, "123"] if case == "kernels" else ([HERE / "vm.lua"] if case == "lua" else [])
            selected = [k for k in bins if k != "before" or key == "matrix"]
            for i in range(-1, rounds):
                for pos, lane in enumerate(rotate(selected, i)):
                    result, err, ns, rss = paired.run([bins[lane], *args], self.tmp, ENV)
                    if err:
                        raise RuntimeError((lane, key, err))
                    sha = self.verify(key, result)
                    self.record(case=key, mode="run", lane=lane, round=i, position=pos, level=3,
                                ns=ns, rss=rss, exit=result[0], sha256=sha,
                                stdout=result[1].decode() if i < 0 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--levels", nargs="+", type=int, default=[0, 2, 3])
    parser.add_argument("--modes", nargs="+", default=["obj", "link"])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--runtime", action="store_true")
    parser.add_argument("--before", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d, args.output.open("x") as log:
        trial = Trial(args.sources.resolve(), Path(d).resolve(), log)
        default_cases = ["lua", "kernels", "sqlite"] if args.runtime else ["lua", "sqlite", "jsmn", "programs", "large"]
        for case in args.cases or default_cases:
            lanes = LANES.copy()
            if args.before and case == "kernels":
                lanes["before"] = args.before.resolve()
            if args.runtime:
                trial.runtimes(case, args.rounds, lanes)
            else:
                trial.builds(case, args.rounds, args.levels, args.modes, lanes)


if __name__ == "__main__":
    main()
