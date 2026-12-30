#!/usr/bin/env python3
"""Cold processes, fresh stores, rotated pairs. Run from the workspace root."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from fixtures import HERE, make

APPLE = sys.platform == "darwin"
BIN = Path("target/release").resolve()
CC = "clang" if APPLE else "gcc"
LANES = {"native": [BIN / "forge-cc-native"]}
if not APPLE:
    LANES["gcc"] = [shutil.which("gcc")]
LANES["clang"] = [shutil.which("clang")]
LANES["forge"] = [BIN / "forge", "cc"]
ENV = dict(os.environ, LC_ALL="C", FORGE_CC_CLANG=shutil.which("clang"))
for key in ("FORGE_NATIVE_CACHE", "FORGE_CC", "FORGE_VERIFY_EACH_PASS", "FORGE_HOME",
            "FORGE_CC_EMBED_IR", "FORGE_CC_LINK_PLAN", "CARGO_MAKEFLAGS", "MAKEFLAGS"):
    ENV.pop(key, None)


def run(args, cwd, env):
    args = [str(x) for x in args]
    with (cwd / "stdout").open("w+b") as out, (cwd / "stderr").open("w+b") as err:
        if APPLE:
            files = [(os.POSIX_SPAWN_DUP2, out.fileno(), 1), (os.POSIX_SPAWN_DUP2, err.fileno(), 2)]
            start = time.perf_counter_ns()
            pid = os.posix_spawn(args[0], args, env, file_actions=files)
            _, status, usage = os.wait4(pid, 0)
            elapsed = time.perf_counter_ns() - start
            rss = usage.ru_maxrss
        else:
            with (cwd / "measurement").open("w+b") as info:
                fd = info.fileno()
                subprocess.run([measure, str(fd), *args], env=env, stdout=out, stderr=err,
                               pass_fds=(fd,), check=True)
                info.seek(0)
                status, elapsed, rss = map(int, info.read().split())
        out.seek(0)
        err.seek(0)
        code = os.waitstatus_to_exitcode(status)
        result = (code, out.read())
        message = err.read().decode(errors="replace").strip()
        if code < 0:
            raise RuntimeError((args, code, message))
        return result, message, elapsed, rss


def order(i):
    # Every block rotates the first position and alternates orientation.
    lanes = list(LANES)
    if (i // len(lanes)) % 2:
        lanes.reverse()
    k = i % len(lanes)
    return lanes[k:] + lanes[:k]


def check(key, val):
    if val != refs[key]:
        raise RuntimeError((key, val, refs[key]))
    return hashlib.sha256(val[1]).hexdigest()


def reference(src, tmp, *args):
    exe = tmp / "ref"
    subprocess.run([CC, "-std=c11", "-O2", src, "-o", exe], check=True, env=ENV)
    return run([exe, *args], tmp, ENV)[0]


def compile_one(key, src, level, mode, lane, i, position, temp):
    with tempfile.TemporaryDirectory(dir=temp) as path:
        root = Path(path)
        obj = root / "case.o"
        exe = root / "case"
        env = dict(ENV, FORGE_HOME=str(root / "store"), TMPDIR=str(root))
        args = list(LANES[lane])
        if i < 0:
            env["FORGE_VERIFY_EACH_PASS"] = "1"
            if lane == "forge":
                args.append("--forge-explain")
        target = obj if mode == "obj" else exe
        if mode == "obj":
            args.append("-c")
        args += ["-std=c11", f"-O{level}", src, "-o", target]
        (code, _), msg, ns, rss = run(args, root, env)
        if code:
            raise RuntimeError((args, code, msg))
        if mode == "obj":
            # Use the same host linker driver for *all* object checks. Its
            # time and resources are outside the object-only measurement.
            subprocess.run([CC, obj, "-o", exe], check=True, env=env)
        result = run([exe], root, env)[0]
        record(key, lane, i, position, mode, level, ns, rss, target, result, msg if i < 0 else "")


def record(key, lane, i, position, mode, level, ns, rss, target, result, log):
    checksum = check(key, result)
    print(json.dumps(dict(system=platform.system(), case=key, lane=lane, round=i,
                          position=position, mode=mode, level=level, ns=ns, rss=rss,
                          size=target.stat().st_size, exit=result[0], sha256=checksum,
                          log=log)), file=output, flush=True)


def runtime(temp, rounds):
    src = HERE / "kernels.c"
    logs = {}
    for lane, cmd in LANES.items():
        env = dict(ENV, FORGE_HOME=str(temp / ("home-" + lane)), FORGE_VERIFY_EACH_PASS="1")
        explain = ["--forge-explain"] if lane == "forge" else []
        r = subprocess.run(cmd + explain + ["-std=c11", "-O3", src, "-o", temp / lane],
                           check=True, env=env, stderr=subprocess.PIPE)
        logs[lane] = r.stderr.decode(errors="replace").strip()
    for key in ["crc32", "matrix", "runs"]:
        refs[key] = reference(src, temp, key, "123")
        for i in range(-1, rounds):
            for pos, lane in enumerate(order(i)):
                exe = temp / lane
                result, _, ns, rss = run([exe, key, "123"], temp, ENV)
                record(key, lane, i, pos, "run", 3, ns, rss, exe, result,
                       logs[lane] if i < 0 else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--cases", nargs="+", default=["tiny", "medium", "programs", "large", "runtime"])
    p.add_argument("--jsmn", type=Path, help="path to the upstream jsmn v1.1.0 header for --cases jsmn")
    opt = p.parse_args()
    refs = {}
    with opt.output.open("x") as output, tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        if not APPLE:
            measure = tmp / "measure"
            subprocess.run([CC, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                            HERE / "measure.c", "-o", measure], check=True, env=ENV)
        cases = make(tmp)
        if "jsmn" in opt.cases:
            if not opt.jsmn:
                p.error("--cases jsmn requires --jsmn path/to/jsmn.h")
            header = opt.jsmn.read_bytes()
            if hashlib.sha256(header).hexdigest() != "1ed6154dedf009212a08a397e9c4ed50a0ce31d5a8301bb294e137ae3188c13b":
                p.error("expected unmodified jsmn v1.1.0")
            (tmp / "jsmn.h").write_bytes(header)
            cases["jsmn"] = tmp / "json.c"
            shutil.copyfile(HERE / "json.c", cases["jsmn"])
        for key in opt.cases:
            if key == "runtime":
                runtime(tmp, opt.rounds)
                continue
            src = cases[key]
            refs[key] = reference(src, tmp)
            for level, mode in itertools.product((0, 2, 3), ("obj", "link")):
                print(time.ctime(), key, level, mode, flush=True)
                for i in range(-1, opt.rounds):
                    for pos, lane in enumerate(order(i)):
                        compile_one(key, src, level, mode, lane, i, pos, tmp)
    print("verified", opt.output, flush=True)
