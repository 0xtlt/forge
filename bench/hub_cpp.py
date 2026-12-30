"""Measure cold and unchanged Hub release builds on macOS.

Run with paths to the baseline and candidate release binaries. Each pair
uses a fresh project and cache. Pass --pch to omit <regex> and exercise
automatic precompiled headers for the shared include prefix.
"""
import argparse
import os
from pathlib import Path
import resource
import subprocess
import tempfile


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(binary, pch):
    with tempfile.TemporaryDirectory(prefix="hub-cpp-") as directory:
        root = Path(directory)
        sources = [f"unit{i}.cpp" for i in range(17)]
        (root / "forge.toml").write_text(f"""
[hub]
schema=1
package='demo'
major=1
default='app'
[modules.app]
lang='cpp'
header='app.hpp'
sources={sources!r}
[targets.app]
kind='bin'
entry='app'
""")
        (root / "app.hpp").write_text("#pragma once\n")
        headers = ["iostream", "vector", "map", "string", "algorithm", "functional"]
        if not pch:
            headers.append("regex")
        prefix = "".join(f"#include <{header}>\n" for header in headers)
        declarations = ""
        calls = ""
        for i, source in enumerate(sources[1:], 1):
            declarations += f"int f{i}(int);\n"
            calls += f"    sum += f{i}(20);\n"
            (root / source).write_text(prefix + f"""int f{i}(int n) {{
    std::map<std::string, int> table;
    for (int j = 0; j < n; ++j) table[std::to_string(j)] += j * {i};
    std::vector<int> values;
    for (auto &entry : table) values.push_back(entry.second);
    std::sort(values.begin(), values.end());
    return values.empty() ? 0 : values.back();
}}
""")
        (root / sources[0]).write_text(prefix + declarations + f"""int main() {{
    long sum = 0;
{calls}    std::cout << sum << std::endl;
    return sum != 2584;
}}
""")
        env = dict(os.environ, CXX="clang++", FORGE_HOME=str(root / "home"), FORGE_STORE=str(root / "store"))
        for phase in ("cold", "unchanged"):
            start = cpu_seconds()
            result = subprocess.run(
                [binary, "build", "--release", "--explain-misses"],
                cwd=root, env=env, text=True, stderr=subprocess.PIPE,
            )
            elapsed = cpu_seconds() - start
            if result.returncode:
                raise SystemExit(result.stderr)
            shared = result.stderr.count("hub pch app")
            local = result.stderr.count("hub local app")
            print(f"{binary} {phase} {elapsed:.3f} CPU s  pch={shared} local={local}", flush=True)
        app, = root.glob("target/forge/*/release/app/bin/app")
        subprocess.run([app], cwd=root, check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path, nargs="+")
    parser.add_argument("--pch", action="store_true")
    args = parser.parse_args()
    for path in args.binaries:
        measure(path.resolve(strict=True), args.pch)
