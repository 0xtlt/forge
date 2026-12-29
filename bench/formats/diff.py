#!/usr/bin/env python3
"""Compare typed values after native parsing and serialization with Python."""
import argparse
import collections
import datetime
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import tomllib

import yaml

HERE = Path(__file__).resolve().parent


class Core(yaml.SafeLoader):
    # PyYAML defaults to YAML 1.1. Use 1.2 Core resolution with its parser.
    yaml_implicit_resolvers = {}


def integer(loader, node):
    value = loader.construct_scalar(node)
    return int(value, 0 if value.startswith(("0x", "0o")) else 10)


for kind, regex in (
    ("null", r"^(?:null|Null|NULL|~|)$"),
    ("bool", r"^(?:true|True|TRUE|false|False|FALSE)$"),
    ("int", r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
    ("float", r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
):
    Core.add_implicit_resolver("tag:yaml.org,2002:" + kind, re.compile(regex), None)
Core.add_constructor("tag:yaml.org,2002:int", integer)


def load_yaml(doc):
    return yaml.load(doc, Loader=Core)


def equivalent(a, b):
    if isinstance(a, (datetime.date, datetime.time)) and isinstance(b, str):
        try:
            if isinstance(a, datetime.datetime):
                return datetime.datetime.fromisoformat(b.replace("z", "Z")) == a
            return type(a).fromisoformat(b) == a
        except ValueError:
            return False
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return a == b


def build(repo, work):
    (work / "src").mkdir(parents=True, exist_ok=True)
    (work / "Cargo.toml").write_text(f'''[package]
name = "compare-formats"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
forge-std = {{ path = "{repo}/crates/forge-std" }}
''')
    shutil.copyfile(HERE / "diff.rs", work / "src/main.rs")
    subprocess.run(["cargo", "build", "--release", "--offline", "--target-dir", "target"],
                   cwd=work, check=True)
    return work / "target/release/compare-formats"


def run(exe, fmt, cases):
    data = "".join(json.dumps(doc, ensure_ascii=False) + "\n" for _, doc in cases)
    p = subprocess.run([exe, fmt], input=data, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    output = list(map(json.loads, p.stdout.rstrip("\n").split("\n")))
    assert len(output) == len(cases)
    return zip(cases, output)


def generated(n):
    rng = random.Random(20260101)
    texts = ["api", "a # b", "a: b", "rocket 🚀", "0o42", "yes", "zéro", "α", "a'b", "\\t", '"', ""]
    for i in range(n):
        name = json.dumps(rng.choice(texts), ensure_ascii=False)
        enabled = rng.choice(["true", "false"])
        ports = ", ".join(str(rng.randrange(1, 65536)) for _ in range(rng.randint(0, 6)))
        memory = rng.randrange(1, 1 << 20)
        ratio = repr(rng.uniform(-1e8, 1e8))
        yield f"case-{i}", f"""name = {name}
enabled = {enabled}
limits.memory = 0x{memory:x}
ports = [{ports}]
ratio = {ratio}
[[workers]]
name = 'worker-{i}'
meta = {{ region = "north", active = {enabled} }}
""", f"""---
name: {name}
enabled: {enabled}
limits: &limits {{memory: 0x{memory:x}}}
ports: [{ports}]
ratio: {ratio}
workers:
  - name: 'worker-{i}'
    limits: *limits
    meta: {{region: north, active: {enabled}}}
    description: {rng.choice(["|", "|-", "|+", ">", ">-", ">+"])}
      first line
      second line

      third
...
"""


def compare(exe, fmt, reader, cases):
    failures = []
    for (name, doc), (ok, out) in run(exe, fmt, cases):
        expected = reader(doc)
        if not ok:
            failures.append((name, out))
            continue
        try:
            actual = reader(out)
        except Exception as e:
            failures.append((name, str(e)))
            continue
        if not equivalent(expected, actual):
            failures.append((name, "value or scalar type differs"))
    print(f"{fmt}: {len(cases)} documents checked, {len(failures)} disagreements")
    for failure in failures[:20]:
        print(*failure)
    return len(failures)


def diagnose_yaml(exe, root, report):
    # The upstream suite also covers streams, explicit tags, complex keys,
    # directives and other productions outside a single Core document.
    cases = []
    expected = {}
    for file in sorted(root.rglob("in.yaml")):
        path = str(file.parent.relative_to(root))
        ref = file.with_name("in.json")
        if file.with_name("error").exists():
            expected[path] = (False, None)
        elif ref.exists():
            try:
                expected[path] = (True, json.loads(ref.read_text()))
            except ValueError:
                continue
        else:
            continue
        cases.append((path, file.read_bytes().decode()))
    counts = collections.Counter()
    details = []
    for (name, doc), (ok, out) in run(exe, "yaml-json", cases):
        valid, want = expected[name]
        if ok and valid:
            actual = json.loads(out)
            if equivalent(want, actual):
                result = "equal"
            else:
                # The JSON fixtures sometimes spell 450.00 as 450. Use exact
                # decimal arithmetic only for comparing JSON number spellings.
                canonical = lambda obj: json.loads(json.dumps(obj), parse_int=Decimal, parse_float=Decimal)
                result = "equal_json_numbers" if equivalent(canonical(want), canonical(actual)) else "different"
        elif ok:
            result = "unexpected_accept"
        elif valid:
            result = "rejected_valid"
        else:
            result = "rejected_invalid"
        counts[result] += 1
        details.append(dict(id=name, status=result, diagnostic="" if ok else out))
    print("YAML extended diagnostic, including non-core cases:", dict(counts))
    report.write_text(json.dumps(details, indent=2) + "\n")
    if any(counts[x] for x in ("unexpected_accept", "different", "rejected_valid")):
        raise SystemExit("inspect the YAML diagnostic before accepting the result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--toml-test", type=Path)
    parser.add_argument("--yaml-suite", type=Path)
    parser.add_argument("--report", type=Path, default=Path("yaml-diagnostic.json"))
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(repo, (args.work or Path(tmp)).resolve())
        samples = list(generated(args.cases))
        tomls = [(k, t) for k, t, _ in samples]
        yamls = [(k, y) for k, _, y in samples]
        yamls += [
            ("core", "[null, ~, TRUE, Null, yes, Off, 0o23, 0x2a, .nan, -.Inf, +12e03, 0., .5, 009]"),
            ("chomp", "x: >+2\n  a\n  b\n\n    c\n\n"),
            ("aliases", "k: &a [1,2]\nv: { ref: *a }\n"),
            ("quoted", r'''["a\nb","a\u00e9","ok\U0001F680",'a''b']'''),
        ]
        for file in [repo / "Cargo.toml", repo / "Cargo.lock", *sorted(repo.glob("crates/*/Cargo.toml"))]:
            tomls.append((str(file.relative_to(repo)), file.read_text()))
        if args.toml_test:
            root = args.toml_test / "tests"
            paths = (root / "files-toml-1.0.0").read_text().splitlines()
            for path in paths:
                if not path.startswith("valid/") or not path.endswith(".toml"):
                    continue
                doc = (root / path).read_bytes().decode("utf-8-sig")
                tomls.append((path, doc))
        failures = compare(exe, "toml", tomllib.loads, tomls)
        failures += compare(exe, "yaml", load_yaml, yamls)
        if args.yaml_suite:
            diagnose_yaml(exe, args.yaml_suite, args.report)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
