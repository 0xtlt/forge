"""Differential checks against an unpacked, unmodified jsmn v1.1.0 tree."""
import argparse
from hashlib import sha256
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(root, tmp, x86):
    header = (root / "jsmn.h").read_bytes()
    if sha256(header).hexdigest() != "1ed6154dedf009212a08a397e9c4ed50a0ce31d5a8301bb294e137ae3188c13b":
        raise ValueError("expected jsmn v1.1.0")
    native = [Path("target/release/forge-cc-native").resolve()]
    cc = ["clang" if sys.platform == "darwin" else "gcc"]
    runner = []
    if x86:
        cc = ["x86_64-linux-gnu-gcc"]
        sysroot = os.environ.get("X86_SYSROOT", "/usr/x86_64-linux-gnu")
        native += ["--target=x86_64-unknown-linux-gnu", "--sysroot=" + sysroot]
        runner = ["qemu-x86_64", "-L", sysroot]
    tests = [("test/tests.c", list(opts), b"")
             for n in range(3)
             for opts in itertools.combinations(["-DJSMN_STRICT=1", "-DJSMN_PARENT_LINKS=1"], n)]
    tests += [("example/simple.c", [], b""),
              ("example/jsondump.c", [], b'{"a":[1,2,"hello"],"b":false}\n')]
    for level in ["-O0", "-O2", "-O3"]:
        for source, options, stdin in tests:
            results = []
            for cmd in [cc, native]:
                exe = tmp / "exe"
                subprocess.run([*cmd, level, "-std=c99", *options, root / source, "-o", exe],
                               env=dict(os.environ, FORGE_VERIFY_EACH_PASS="1"), check=True)
                run = subprocess.run([*runner, exe], input=stdin, capture_output=True, timeout=30)
                results.append((run.stdout, run.stderr, run.returncode))
            if results[0] != results[1] or results[0][-1] != 0:
                raise RuntimeError((source, options, level, results))
            if source == "test/tests.c" and b"PASSED: 16\nFAILED: 0" not in results[0][0]:
                raise RuntimeError(results)
            print(level, source, *options, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--x86", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        verify(args.source, Path(work), args.x86)
