"""Paired Hub wall times after editing every provider with warm compiler caches.

Pass the baseline and candidate Forge binaries, in that order. The mixed graph
needs macOS, Swift, Go, Rust, C++, C and Zig. The release graph isolates the
Zig frontend and its probes. Each image is executed outside the timed region.
"""

import argparse
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time


def project(root, mixed, delta):
    modules = []
    manifest = """[hub]
schema=1
package='demo'
major=1
default='app'
[targets.app]
kind='bin'
entry='app'
"""

    def provider(name, lang, config, filename, body):
        nonlocal manifest
        modules.append(name)
        manifest += f"""
[modules.{name}]
lang='{lang}'
{config}
exports=['fn gain(x:u32)->u32']
"""
        (root / filename).write_text(body.replace("DELTA", str(delta)))

    if mixed:
        (root / "g").mkdir(exist_ok=True)
        (root / "g/go.mod").write_text("module example.org/g\n\ngo 1.24\n")
        provider("alpha", "c", "sources=['a.c']", "a.c", "static uint32_t gain(uint32_t x){return x+DELTA;}")
        provider("beta", "cpp", "sources=['b.cpp']", "b.cpp", "uint32_t gain(uint32_t x) noexcept {return x+DELTA;}")
        provider("gamma", "go", "go_mod='g/go.mod'\npackage='.'", "g/g.go", "package g\nfunc Gain(x uint32) uint32 {return x+DELTA}")
        provider("rho", "rust", "root='r.rs'", "r.rs", "pub fn gain(x:u32)->u32{x+DELTA}")
        provider("sigma", "swift", "sources=['s.swift']", "s.swift", "func gain(_ x: UInt32) -> UInt32 { x &+ DELTA }")
    for i in range(1 if mixed else 8):
        provider(f"z{i}", "zig", f"root='z{i}.zig'", f"z{i}.zig", "pub fn gain(x:u32) u32 {return x +% DELTA;}")
    call = "0"
    for name in modules:
        call = f"{name}_gain({call})"
    (root / "app.c").write_text(f"int main(void){{return {call} != {delta * len(modules)};}}")
    (root / "forge.toml").write_text(manifest + f"\n[modules.app]\nlang='c'\nsources=['app.c']\ndeps={modules!r}\n")


def measure(binary, home, mixed, delta):
    root = home / "project"
    root.mkdir(exist_ok=True, parents=True)
    project(root, mixed, delta)
    env = dict(os.environ, FORGE_HOME=str(home), FORGE_STORE=str(home / "store"), FORGE_JOBS="4")
    flags = [] if mixed else ["--release", "--no-store"]
    start = time.perf_counter_ns()
    build = subprocess.run([binary, "build", *flags], cwd=root, env=env, capture_output=True)
    ms = (time.perf_counter_ns() - start) / 1e6
    if build.returncode:
        raise SystemExit(build.stderr.decode(errors="replace"))
    image, = root.glob("target/forge/*/*/app/bin/app")
    subprocess.run([image], check=True)
    return ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path, nargs=2)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--zig-only", action="store_true")
    args = parser.parse_args()
    binaries = [p.resolve(strict=True) for p in args.binaries]
    rng = random.Random(42)
    for mixed in ([False] if args.zig_only else [False, True]):
        with tempfile.TemporaryDirectory(prefix="hub-cache-") as directory:
            label = "mixed-dev" if mixed else "zig-release"
            samples = [[], []]
            for i in range(args.rounds + 1):
                for j in rng.sample([0, 1], 2):
                    ms = measure(binaries[j], Path(directory) / str(j), mixed, i + 1)
                    print(label, i or "warmup", binaries[j], f"{ms:.3f} ms", flush=True)
                    if i:
                        samples[j].append(ms)
            for binary, times in zip(binaries, samples):
                p90 = sorted(times)[(9 * len(times) - 1) // 10]
                print(f"{binary} median {statistics.median(times):.3f} ms, p90 {p90:.3f} ms")
            print(f"{label} ratio of medians {statistics.median(samples[0]) / statistics.median(samples[1]):.4f}x")


if __name__ == "__main__":
    main()
