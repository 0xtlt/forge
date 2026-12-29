"""Run cross-emitted ELF objects against GCC or Clang on arm64 and the Debian x86-64 sysroot."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "tests/c"
SOURCES = {p.stem: p for p in C.glob("*.c")}
SOURCES["programs"] = ROOT.parent / "forge-llvm-ir/tests/c/programs.c"
SOURCES["kernels"] = ROOT / "bench/kernels.c"
NATIVE = Path("target/release/forge-cc-native").resolve()


def invoke(cmd, **kwargs):
    with subprocess.Popen(cmd, start_new_session=True, **kwargs) as proc:
        try:
            out, err = proc.communicate(timeout=30)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def build(cmd):
    invoke(cmd, env=dict(os.environ, FORGE_VERIFY_EACH_PASS="1")).check_returncode()


def run(cmd):
    r = invoke(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode < 0:
        raise RuntimeError((cmd, r.returncode, r.stderr))
    return r.returncode, r.stdout


def check(arch, tmp, objects, clang):
    x86 = arch == "x86_64"
    cc = ["x86_64-linux-gnu-gcc" if x86 else "gcc"]
    if clang:
        cc = [clang, f"--target={arch}-linux-gnu"]
    sysroot = Path(os.environ.get("X86_SYSROOT", "/usr/x86_64-linux-gnu"))
    runner = ["qemu-x86_64", "-L", sysroot] if x86 else []
    count = 0
    for level in range(4):
        flags = [f"-O{level}", "-std=c11", "-I", C, "-DFLAG=42", "-DREMOVED", "-UREMOVED"]
        objs = {}
        for key, source in SOURCES.items():
            obj = (objects or tmp) / f"{arch}-{level}-{key}.o"
            if objects is None:
                headers = ["-fsystem-headers"] if key in ("hosted", "resume", "binary64") else []
                if key == "binary64":
                    headers.append("-mlong-double-64")
                if headers and x86:
                    headers += ["-isystem", sysroot / "include"]
                build([NATIVE, "--target", arch + "-unknown-linux-gnu", *flags,
                       *headers, "-c", source, "-o", obj])
            objs[key] = obj
        for key, source in SOURCES.items():
            if key == "callee":
                continue
            test, ref = tmp / "test", tmp / "ref"
            libs = ["-lm"] if key in ("binary64", "guarded") else []
            if key == "caller":
                build([*cc, *flags, source, SOURCES["callee"], "-o", ref])
                variants = [[objs[key], objs["callee"]], [source, objs["callee"]],
                            [objs[key], SOURCES["callee"]]]
            else:
                build([*cc, *flags, source, *libs, "-o", ref])
                variants = [[objs[key]]]
            cases = [["crc32", "123"], ["runs", "123"], ["matrix", "123"]] if key == "kernels" else [[]]
            for variant in variants:
                build([*cc, *flags, *variant, *libs, "-o", test])
                for args in cases:
                    actual = run([*runner, test, *args])
                    expected = run([*runner, ref, *args])
                    if key in ("declarators", "portable", "compatibility", "binary64") and expected != (0, b""):
                        raise RuntimeError((arch, level, key, "reference failed", expected))
                    if actual != expected:
                        raise RuntimeError((arch, level, variant, args, expected, actual))
                    count += 1
        for callee in [SOURCES["callee"], objs["callee"]]:
            build([*cc, *flags, ROOT / "tests/memory.c", callee, "-o", test])
            if run([*runner, test]) != (0, b"175 1\n"):
                raise RuntimeError((arch, level, callee, "memory access check failed"))
        count += 1
        if x86:
            source = ROOT / "tests/unprototyped.c"
            obj = (objects or tmp) / f"{arch}-{level}-unprototyped.o"
            if objects is None:
                build([NATIVE, "--target", "x86_64-unknown-linux-gnu", *flags,
                       "-c", source, "-o", obj])
            callee = tmp / "vf.o"
            build([*cc, *flags, "-DCALLEE", "-c", source, "-o", callee])
            for caller in [source, obj]:
                build([*cc, *flags, "-fno-builtin", caller, callee, "-o", test])
                actual = run([*runner, test])
                if actual != (0, b"1.50"):
                    raise RuntimeError((arch, level, caller, "unprototyped call", actual))
                count += 1
        # GCC and Clang disagree on the packed x86 member and on arm64
        # records containing a union of zero-length arrays. Check each
        # disputed case against the selected platform convention.
        fixtures = ["hfa-aarch64"]
        if x86 and clang:
            fixtures.append("packed-sysv")
        for fixture in fixtures:
            src = ROOT / f"tests/{fixture}.c"
            defines = []
            name = "packed" if fixture == "packed-sysv" else "hfa"
            if clang and name == "hfa":
                # GCC does not accept a flexible member alone.
                # SysV Clang passes flexible records in memory. GCC and
                # Forge use the fixed prefix, including for nested tails.
                if x86:
                    # The mixed float/int[0] record follows Clang, unlike GCC.
                    defines.extend(["-DOMIT_FLEX", "-DCHECK_SYSV_ZERO"])
                else:
                    defines.extend(["-DBARE_FLEX", "-DOMIT_WRAPPED"])
                name += "-clang"
            for role in ["caller", "callee"]:
                obj = (objects or tmp) / f"{arch}-{level}-{name}-{role}.o"
                if objects is None:
                    define = ["-DCALLEE"] if role == "callee" else []
                    build([NATIVE, "--target", arch + "-unknown-linux-gnu", *flags,
                           *defines, *define, "-c", src, "-o", obj])
                define = ["-DCALLEE"] if role == "caller" else []
                build([*cc, *flags, *defines, *define, src, obj, "-o", test])
                actual = run([*runner, test])
                if actual != (0, b""):
                    raise RuntimeError((arch, level, role, fixture, actual))
                count += 1
        print(arch, level, count, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clang", metavar="PATH", help="use this Clang driver as the reference compiler")
    p.add_argument("--objects", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--arch", nargs="+", default=["aarch64", "x86_64"])
    opts = p.parse_args()
    if opts.json:
        SOURCES["json"] = opts.json
    with tempfile.TemporaryDirectory() as work:
        for arch in opts.arch:
            check(arch, Path(work), opts.objects, opts.clang)
