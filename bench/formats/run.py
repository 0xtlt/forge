#!/usr/bin/env python3
"""Compare typed configuration codecs on the same generated service inventory."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median, quantiles
import subprocess
import tempfile
from time import perf_counter_ns
import tomllib
import yaml

HERE = Path(__file__).resolve().parent
# "string" runs the same native codec with String to isolate the effect of storage.
CASES = ("forge-yaml", "string-yaml", "serde-yaml", "forge-toml", "string-toml", "serde-toml")
REFERENCES = {"yaml": 'serde_yaml = "=0.9.34"', "toml": 'toml = "=1.2.3"'}
ENV = os.environ.copy()
ENV.update(CARGO_BUILD_JOBS="2", CARGO_TERM_COLOR="never")
for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS", "CARGO_TARGET_DIR",
            "CARGO_ENCODED_RUSTFLAGS"):
    ENV.pop(key, None)


def corpus(rows):
    services = []
    ys = ['version: 3', 'region: "eu-west"', 'services:']
    ts = ['version = 3', 'region = "eu-west"']
    for i in range(rows):
        service = dict(name=f"service-{i:04d}", team=("billing", "search", "catalog", "ops")[i % 4],
                       enabled=i % 5 != 0, replicas=i % 12 + 1, ports=[8000 + i % 100, 8443],
                       tags=["public" if i % 2 else "internal", f"shard-{i % 32}"],
                       weight=(i % 31 + 1) / 32.0)
        if i % 3:
            service["contact"] = f"oncall-{i % 20}@example.org"
        services.append(service)
        ts += ["", "[[services]]"]
        for j, (key, value) in enumerate(service.items()):
            val = json.dumps(value, ensure_ascii=False)
            ys.append(("  - " if j == 0 else "    ") + key + ": " + val)
            ts.append(key + " = " + val)
    expected = dict(version=3, region="eu-west", services=services)
    return expected, {"yaml": "\n".join(ys) + "\n", "toml": "\n".join(ts) + "\n"}


def verify(fmt, text, expected):
    value = yaml.safe_load(text) if fmt == "yaml" else tomllib.loads(text)
    if value != expected:
        raise ValueError(f"{fmt} output differs from the independent service inventory")


def command(cmd, cwd, log):
    start = perf_counter_ns()
    p = subprocess.run(cmd, env=ENV, cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    elapsed = perf_counter_ns() - start
    log.write_text("$ " + " ".join(map(str, cmd)) + "\n" + p.stdout)
    if p.returncode:
        raise ValueError(f"{log.name} failed\n{p.stdout[-2200:]}")
    return elapsed


def prepare(args, root, case, timing):
    backend, fmt = case.split("-")
    src = root / "src"
    src.mkdir(exist_ok=True, parents=True)
    if backend in ("forge", "string"):
        dep = f'forge-std = {{ path = "{args.repo}/crates/forge-std", default-features = false, features = ["{fmt}"] }}'
        text = "forge_std::CompactStr" if backend == "forge" else "String"
        imports = f"pub use forge_std::{fmt} as codec;\nuse forge_std::{{Serialize, Deserialize}};\ntype Text = {text};\n"
    else:
        dep = 'serde = { version = "=1.0.230", features = ["derive"] }\n' + REFERENCES[fmt]
        implementation = "serde_yaml" if fmt == "yaml" else "toml"
        imports = f"pub use {implementation} as codec;\nuse serde::{{Serialize, Deserialize}};\ntype Text = String;\n"
    (root / "Cargo.toml").write_text(f'''[package]
name = "service-inventory"
version = "0.1.0"
edition = "2021"
[features]
count = []
[dependencies]
{dep}
[workspace]
''')
    (src / "model.rs").write_text(imports + (HERE / "model.rs").read_text())
    shutil.copyfile(HERE / ("measure.rs" if timing else "probe.rs"), src / "main.rs")
    if timing:
        counter = (HERE.parent / "json/measure.rs").read_text().split("mod counter {", 1)[1].split("\n}", 1)[0]
        (src / "counter.rs").write_text(counter)
    lock = args.out / "locks" / (case + ".lock")
    if not lock.exists() and args.locks:
        shutil.copyfile(args.locks / lock.name, lock)
    if lock.exists():
        shutil.copyfile(lock, root / "Cargo.lock")
    else:
        command(["cargo", "generate-lockfile"], root, args.out / "logs" / (case + "-lock.log"))
        shutil.copyfile(root / "Cargo.lock", lock)


def build(args, root, label, count=False):
    cmd = ["cargo", "build", "--release", "--locked", "--offline"]
    if count:
        cmd += ["--features", "count"]
    return command(cmd, root, args.out / "logs" / f"{label}.log")


def instrument(args):
    for case in CASES:
        root = args.work / case
        prepare(args, root, case, True)
        command(["cargo", "fetch", "--locked"], root, args.out / "logs" / (case + "-fetch.log"))
        for mode in ("timer", "count"):
            build(args, root, f"{case}-{mode}", count=mode == "count")
            shutil.copyfile(root / "target/release/service-inventory", root / mode)
            (root / mode).chmod(0o700)
        print(f"built {case}", flush=True)


def sample(args, case, kind, rounds):
    fmt = case.split("-")[1]
    root = args.work / case
    p = subprocess.check_output(["taskset", "-c", str(args.cpu), root / kind, args.work / f"in.{fmt}",
                                 str(rounds), str(args.rows), root / f"out.{fmt}"], text=True, env=ENV)
    rows = [[int(v) for v in row] for row in csv.reader(p.splitlines())]
    assert [r[0] for r in rows] == list(range(rounds + 1))
    return rows


def runtime(args, expected):
    jobs = list(CASES)
    rng = random.Random(137019)
    with (args.out / "allocations.csv").open("w", newline="") as af, \
            (args.out / "runtime.csv").open("w", newline="") as tf:
        counts, times = csv.writer(af), csv.writer(tf)
        counts.writerow(["case", "iteration", "decode_alloc", "decode_realloc", "encode_alloc",
                         "encode_realloc", "decode_total", "encode_total", "decode_live_bytes", "encode_live_bytes"])
        times.writerow(["case", "block", "iteration", "decode_ns", "encode_ns"])
        for case in jobs:
            rows = sample(args, case, "count", 2)
            if len({tuple(row[1:]) for row in rows}) != 1:
                raise ValueError(f"unstable allocation count for {case}: {rows}")
            for trial, da, dr, ea, er, dec_bytes, enc_bytes in rows:
                counts.writerow([case, trial, da, dr, ea, er, da+dr, ea+er, dec_bytes, enc_bytes])
            fmt = case.split("-")[1]
            verify(fmt, (args.work / case / f"out.{fmt}").read_text(), expected)
        for block in range(1, args.blocks + 1):
            rng.shuffle(jobs)
            for case in jobs:
                for trial, dec, enc in sample(args, case, "timer", args.rounds):
                    times.writerow([case, block, trial, dec, enc])
                tf.flush()
            print("runtime block", block, flush=True)
    outputs = {}
    for case in jobs:
        fmt = case.split("-")[1]
        path = args.work / case / f"out.{fmt}"
        verify(fmt, path.read_text(), expected)
        outputs[case] = digest(path.read_bytes())
    for fmt in ("yaml", "toml"):
        assert outputs["forge-" + fmt] == outputs["string-" + fmt]
    (args.out / "outputs.json").write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n")


def builds(args, expected, docs):
    jobs = list(CASES)
    rng = random.Random(20260101)
    with (args.out / "builds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "iteration", "stage", "ns", "bytes"])
        for i in range(1, args.build_rounds + 1):
            rng.shuffle(jobs)
            for case in jobs:
                fmt = case.split("-")[1]
                with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                    root = Path(tmp)
                    prepare(args, root, case, False)
                    for stage in ("cold", "noop", "edit", "schema"):
                        if stage == "edit":
                            src = root / "src/main.rs"
                            old, new = "String::new()", "String::with_capacity(4096)"
                        elif stage == "schema":
                            src = root / "src/model.rs"
                            old, new = "replicas:", '#[serde(rename = "replicas")] copies:'
                        if stage in ("edit", "schema"):
                            before = src.read_text()
                            assert before.count(old) == 1
                            src.write_text(before.replace(old, new))
                        ns = build(args, root, f"{case}-{i}-{stage}")
                        exe = root / "target/release/service-inventory"
                        text = subprocess.check_output([exe], input=docs[fmt], text=True, env=ENV)
                        if stage == "cold":
                            verify(fmt, text, expected)
                            canonical = text
                        assert text == canonical
                        writer.writerow([case, i, stage, ns, exe.stat().st_size])
                        f.flush()
                print(f"build {i} {case}", flush=True)


def digest(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def summarize(out):
    def group(filename, labels):
        entries = defaultdict(list)
        with (out / filename).open(newline="") as f:
            for row in csv.DictReader(f):
                if row["iteration"] != "0":
                    entries[tuple(row[k] for k in labels)].append(row)
        return entries

    def ms(ns):
        return round(ns/1e6, 5)

    if (out / "runtime.csv").exists():
        data = group("runtime.csv", ["case"])
        counts = group("allocations.csv", ["case"])
        with (out / "runtime-medians.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "n", "decode_ms", "encode_ms", "combined_ms", "decode_total",
                        "encode_total", "combined_q1_ms", "combined_q3_ms"])
            for key, records in sorted(data.items()):
                dec = [int(x["decode_ns"]) for x in records]
                enc = [int(x["encode_ns"]) for x in records]
                combined = [a+b for a, b in zip(dec, enc)]
                q1, _, q3 = quantiles(combined, method="inclusive") if len(combined)>1 else [combined[0]]*3
                alloc = counts[key][0]
                w.writerow([*key, len(records), ms(median(dec)), ms(median(enc)), ms(median(combined)),
                            alloc["decode_total"], alloc["encode_total"], ms(q1), ms(q3)])
    if (out / "builds.csv").exists():
        data = group("builds.csv", ["case", "stage"])
        with (out / "build-medians.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "stage", "n", "ms", "bytes"])
            for key, records in sorted(data.items()):
                w.writerow([*key, len(records), ms(median(int(x["ns"]) for x in records)),
                            median(int(x["bytes"]) for x in records)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--work", type=Path)
    parser.add_argument("--locks", type=Path)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--build-rounds", type=int, default=5)
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--stages", nargs="+", choices=["instrument", "runtime", "builds", "summary"],
                        default=["instrument", "runtime", "builds"])
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.repo = args.repo.resolve()
    if args.stages == ["summary"]:
        summarize(args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        args.work = (args.work or Path(tmp)).resolve()
        for d in [args.work, args.out / "logs", args.out / "locks"]:
            d.mkdir(exist_ok=True, parents=True)
        expected, docs = corpus(args.rows)
        def version(*args_):
            return subprocess.check_output(args_, cwd=args.repo, text=True, env=ENV).strip()
        meta = {"source": version("git", "rev-parse", "HEAD"),
                "rustc": version("rustc", "-vV"), "cargo": version("cargo", "-V"),
                "pyyaml": yaml.__version__, "python": version("python3", "--version"),
                "rows": args.rows, "cpu": args.cpu, "jobs": 2, "blocks": args.blocks,
                "rounds": args.rounds, "build_rounds": args.build_rounds,
                "inputs": {fmt: digest(text.encode()) for fmt, text in docs.items()}}
        for fmt, text in docs.items():
            (args.work / f"in.{fmt}").write_text(text)
            verify(fmt, text, expected)
        (args.out / "corpus.json").write_text(json.dumps(meta, indent=2) + "\n")
        if "instrument" in args.stages:
            instrument(args)
        if "runtime" in args.stages:
            runtime(args, expected)
        if "builds" in args.stages:
            builds(args, expected, docs)
        summarize(args.out)


if __name__ == "__main__":
    main()
