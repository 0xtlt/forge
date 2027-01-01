#!/usr/bin/env python3
"""Audit the complete upstream matrix. Emit one CSV row per lane and cell."""
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

from upstream import SUITE

BUILDS = ("lua", "sqlite", "large", "programs", "jsmn")
RUNS = ("lua", "sqlite", "crc32", "runs", "matrix")


def audit(paths, *, without_lua=False):
    cells = defaultdict(lambda: defaultdict(dict))
    expected = {}
    systems = set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            system, case, level, mode = cell = tuple(r[k] for k in ("system", "case", "level", "mode"))
            systems.add(system)
            i, lane = r["round"], r["lane"]
            if r["exit"] != (42 if case == "programs" else 0):
                raise ValueError(f"{cell} {lane} failed")
            if i == -1 and hashlib.sha256(r["stdout"].encode()).hexdigest() != r["sha256"]:
                raise ValueError(f"{cell} {lane} inconsistent warmup output")
            key = "matrix" if case == "kernels" else case
            checks = {key: r["sha256"], **r.get("tests", {})}
            if case == "lua" and i == -1 and mode != "run" and set(r["tests"]) != set(SUITE):
                raise ValueError(f"{cell} {lane} incomplete suite")
            for key, sha in checks.items():
                if expected.setdefault(key, sha) != sha:
                    raise ValueError(f"{cell} {lane} output mismatch in {key}")
            if i in cells[cell][lane] or r["ns"] <= 0 or r["rss"] <= 0:
                raise ValueError(f"{cell} {lane} bad sample {i}")
            cells[cell][lane][i] = r

    if not systems:
        raise ValueError("empty measurement set")
    baseline = any("before" in rows for rows in cells.values())
    for system in sorted(systems):
        required = {(system, case, level, mode) for case in BUILDS
                    for level in (0, 2, 3) for mode in ("obj", "link")}
        required |= {(system, case, 3, "run") for case in RUNS}
        required |= {(system, case, 3, "runtime-build") for case in ("lua", "sqlite", "kernels")}
        if without_lua:
            required = {cell for cell in required if cell[1] != "lua"}
        actual = {c for c in cells if c[0] == system}
        if actual != required:
            raise ValueError(f"unexpected or missing cells: {actual ^ required}")

    for cell in sorted(cells):
        system, case, level, mode = cell
        rows = cells[cell]
        lanes = {"native", "clang"} | ({"gcc"} if system == "Linux" else set())
        if baseline and (case, mode) in (("kernels", "runtime-build"), ("matrix", "run")):
            lanes.add("before")
        if set(rows) != lanes:
            raise ValueError(f"{cell} unexpected or missing lanes")
        rounds = len(rows["native"]) - 1
        if mode == "runtime-build":
            if rounds != 0:
                raise ValueError(f"{cell} unexpected runtime build count")
        elif rounds < 10:
            raise ValueError(f"{cell} too few pairs")
        for lane in lanes:
            if set(rows[lane]) != set(range(-1, rounds)):
                raise ValueError(f"{cell} {lane} incomplete pairs")
        for i in range(-1, rounds):
            if {rows[lane][i]["position"] for lane in lanes} != set(range(len(lanes))):
                raise ValueError(f"{cell} bad ordering in round {i}")
        if mode == "runtime-build":
            continue
        for lane in sorted(lanes):
            samples = [rows[lane][i] for i in range(rounds)]
            times = [r["ns"] / 1e6 for r in samples]
            ratios = [r["ns"] / rows["native"][i]["ns"] for i, r in enumerate(samples)]
            q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
            yield (*cell, lane, rounds, q1, median, q3,
                   statistics.median(r["rss"] for r in samples),
                   statistics.median(ratios), sum(x > 1 for x in ratios), expected[case])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-lua", action="store_true", help="Require the matrix without Lua")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    rows = list(audit(args.paths, without_lua=args.without_lua))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("system case level mode lane rounds q1_ms median_ms q3_ms median_rss_bytes lane_over_native native_wins sha256".split())
    writer.writerows(rows)
