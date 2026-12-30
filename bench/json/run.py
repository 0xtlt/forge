#!/usr/bin/env python3
"""Measure isolated release builds, allocations and throughput on GH Archive."""
import argparse
import contextlib
import csv
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile

import corpus
from harness import Harness, CASES, TOOLS
from summarize import summarize

HERE = Path(__file__).resolve().parent
DATA = {"full": "full.json", "projected": "projected.json", "ndjson": "events.ndjson"}


def inputs(h):
    stamp = h.out / "corpus.json"
    if stamp.exists():
        info = json.loads(stamp.read_text())
        if info["files"][corpus.URL.rsplit("/", 1)[1]]["sha256"] != corpus.SHA256:
            raise ValueError("unexpected archive")
        if all((h.data / name).is_file() and corpus.digest(h.data / name) == f["sha256"]
               for name, f in info["files"].items()):
            return
    stamp.write_text(json.dumps(corpus.prepare(h.data), indent=2, sort_keys=True) + "\n")


def instrument(h):
    for case in h.args.cases:
        path = h.work / "runtime" / case
        label = "runtime-" + case
        h.prepare(path, case, "measure.rs", label)
        for tool in TOOLS:
            target = h.work / "targets" / tool
            for kind in ("count", "timer"):
                h.build(tool, path, target, h.work / "runtime-store",
                        f"{label}-{tool}-{kind}", count=kind == "count")
                dest = path / f"{tool}-{kind}"
                shutil.copy2(target / "release/events", dest)
            print("built", case, tool, flush=True)


def workloads(h):
    jobs = []
    for case in h.args.cases:
        for tool in TOOLS:
            for name in ("full", "projected"):
                jobs.append((name, "slice", tool, case))
            if case in ("serde-owned", "json-compact", "std-compact", "all-compact"):
                jobs += [("ndjson", "stream", tool, case), ("full", "str", tool, case)]
    if h.args.blood:
        jobs += [(name, "slice", "blood", "blood-str") for name in ("full", "projected")]
    return jobs


def runtime(h):
    jobs = workloads(h)
    expected = h.data / "projected.json"
    rng = random.Random(20260101)
    common = ["input", "api", "tool", "case", "block", "iteration"]
    with (h.out / "allocations.csv").open("w", newline="") as af, \
            (h.out / "runtime.csv").open("w", newline="") as tf:
        counts, times = csv.writer(af), csv.writer(tf)
        counts.writerow(common + ["decode_alloc", "decode_realloc", "encode_alloc",
                                  "encode_realloc", "decode_total", "encode_total",
                                  "decode_live_bytes", "encode_live_bytes"])
        times.writerow(common + ["decode_ns", "encode_ns"])
        for name, mode, tool, case in jobs:
            if tool == "blood":
                continue
            path = h.work / "runtime" / case
            rows = h.sample([path / f"{tool}-count", h.data / DATA[name], expected, mode, "2"])
            if len(rows) != 3 or len({tuple(row[1:]) for row in rows}) != 1:
                raise ValueError(f"unstable allocation count for {case}: {rows}")
            for trial, da, dr, ea, er, dec_bytes, enc_bytes in rows:
                if case in ("json-compact", "std-compact", "all-compact") and da + dr + ea + er > 3:
                    raise ValueError(f"{case} exceeded the allocation budget")
                counts.writerow([name, mode, tool, case, 0, trial, da, dr, ea, er, da+dr, ea+er,
                                 dec_bytes, enc_bytes])
        for block in range(1, h.args.blocks + 1):
            rng.shuffle(jobs)
            for name, mode, tool, case in jobs:
                cmd = [h.data / DATA[name], expected]
                if tool == "blood":
                    cmd = [h.args.blood, *cmd]
                else:
                    cmd = [h.work / "runtime" / case / f"{tool}-timer", *cmd, mode]
                rows = h.sample([*cmd, str(h.args.rounds)])
                if [r[0] for r in rows] != list(range(h.args.rounds+1)):
                    raise ValueError(f"incomplete samples for {case}")
                for trial, dec, enc, *extra in rows:
                    key = [name, mode, tool, case, block, trial]
                    times.writerow([*key, dec, enc])
                    if tool == "blood":
                        counts.writerow([*key, "", "", "", "", *extra, "", ""])
                af.flush()
                tf.flush()
            print("runtime block", block, flush=True)


def store_hits(text):
    got = re.search(r"(\d+) units? from the store", text)
    return int(got.group(1)) if got else ""


def sizes(exe):
    stripped = exe.with_name("events-stripped")
    subprocess.run(["strip", "-o", stripped, exe], check=True)
    return exe.stat().st_size, stripped.stat().st_size


def builds(h):
    rng = random.Random(137019)
    jobs = [(tool, case) for tool in TOOLS for case in h.args.cases
            if case in ("serde-owned", "json-compact", "std-compact", "all-compact")]
    with (h.out / "builds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tool", "case", "iteration", "stage", "ns",
                         "store_hits", "bytes", "stripped_bytes"])
        for trial in range(1, h.args.build_rounds + 1):
            rng.shuffle(jobs)
            for tool, case in jobs:
                label = f"build-{trial}-{tool}-{case}"
                with tempfile.TemporaryDirectory(dir=h.work, prefix="build-") as directory:
                    root = Path(directory)
                    store = root / "store"
                    client = root / "consumer"
                    stages = ["cold", "noop", "edit", "schema"]
                    if tool == "forge":
                        stages.append("warm")
                    add_ns = h.prepare(client, case, "probe.rs", label)
                    key = [tool, case, trial]
                    if add_ns is not None:
                        writer.writerow([*key, "add", add_ns, "", "", ""])
                    for stage in stages:
                        if stage == "edit":
                            source = client / "src/main.rs"
                            original = source.read_text()
                            changed = original.replace("Vec::new()", "Vec::with_capacity(4096)")
                            if original == changed:
                                raise ValueError("edit no longer matches")
                            source.write_text(changed)
                        if stage == "schema":
                            source = client / "src/model.rs"
                            annotation = "serde" if case == "serde-owned" else "forge"
                            original = source.read_text()
                            old_field = "    created_at: Field,"
                            if original.count(old_field) != 1:
                                raise ValueError("schema edit no longer matches")
                            source.write_text(original.replace(old_field,
                                f'    #[{annotation}(rename = "created_at")]\n    timestamp: Field,'))
                        if stage == "warm":
                            # New package, different executable, fresh Cargo target.
                            # Only dependencies can be reused across the two builds.
                            client = root / "second"
                            h.prepare(client, case, "probe.rs", label + "-second")
                            manifest = client / "Cargo.toml"
                            manifest.write_text(manifest.read_text().replace(
                                'name = "events"', 'name = "events_second"'))
                            lock = client / "Cargo.lock"
                            lock.write_text(lock.read_text().replace(
                                'name = "events"', 'name = "events_second"'))
                            if case in ("std-compact", "all-compact"):
                                # Measure the opt-in warm command on an empty store.
                                store = root / "prewarmed-store"
                                modules = ["json"] if case == "std-compact" else []
                                ns, log = h.invoke([h.forge, "std", "warm", "--release", *modules],
                                                   root, label + "-prime", store=store)
                                writer.writerow([*key, "prime", ns, store_hits(log), "", ""])
                        target = client / "target"
                        ns, log = h.build(tool, client, target, store, label + "-" + stage)
                        exe = target / "release" / ("events_second" if stage == "warm" else "events")
                        h.verify_probe(exe)
                        hits = store_hits(log)
                        if stage == "cold" and hits not in (0, ""):
                            raise ValueError(f"unexpected cold store hits for {label}")
                        expected_hits = {"std-compact": 5, "all-compact": 7}.get(case)
                        if stage == "warm" and expected_hits and hits != expected_hits:
                            raise ValueError(f"expected {expected_hits} bundled units to hit for {label}")
                        writer.writerow([*key, stage, ns, hits, *sizes(exe)])
                        f.flush()
                print(label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--forge", type=Path)
    parser.add_argument("--blood", type=Path, help="compiled Blood example")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--locks", type=Path, help="previously recorded client lockfiles")
    parser.add_argument("--work", type=Path, help="retain this dedicated scratch directory between stages")
    parser.add_argument("--cpu", type=int, help="pin measured processes with taskset")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--build-rounds", type=int, default=5)
    parser.add_argument("--stages", nargs="+", choices=["instrument", "runtime", "builds"],
                        default=["instrument", "runtime", "builds"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    if min(args.blocks, args.rounds, args.build_rounds) < 1:
        parser.error("round counts must be positive")
    if args.blood:
        args.blood = args.blood.resolve()
    with contextlib.ExitStack() as stack:
        if not args.work:
            args.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        h = Harness(args)
        h.info()
        inputs(h)
        for stage in args.stages:
            {"builds": builds, "instrument": instrument, "runtime": runtime}[stage](h)
        summarize(h.out)


if __name__ == "__main__":
    main()
