#!/usr/bin/env python3
"""Check paired JSONL records and print reproducible per-cell statistics."""
import csv
import json
from pathlib import Path
from statistics import median, quantiles
import sys


def summarize(paths):
    cells = {}
    outputs = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            case = row["case"]
            result = row["exit"], row["sha256"]
            if result != outputs.setdefault(case, result):
                raise ValueError(f"{case}: inconsistent output or exit status")
            key = row["system"], case, row["mode"], row["level"]
            trial = cells.setdefault(key, {}).setdefault(row["round"], {})
            if row["lane"] in trial:
                raise ValueError(f"{key}: duplicate compiler in round {row['round']}")
            trial[row["lane"]] = row

    for key, trials in cells.items():
        lanes = ["native", "gcc", "clang", "forge"] if key[0] == "Linux" else ["native", "clang", "forge"]
        n = len(trials) - 1
        if n < 15 or set(trials) != set(range(-1, n)):
            raise ValueError(f"{key}: need warmup and at least 15 consecutive trials")
        for trial in trials.values():
            if set(trial) != set(lanes) or {r["position"] for r in trial.values()} != set(range(len(lanes))):
                raise ValueError(f"{key}: incomplete pair")
        for lane in lanes:
            rows = [trials[i][lane] for i in range(n)]
            times = [r["ns"] / 1e6 for r in rows]
            ratios = [r["ns"] / trials[i]["native"]["ns"] for i, r in enumerate(rows)]
            low, _, high = quantiles(times, n=4, method="inclusive")
            yield dict(system=key[0], case=key[1], mode=key[2], level=key[3], lane=lane,
                       rounds=n, median_ms=median(times), q1_ms=low, q3_ms=high,
                       median_rss_bytes=median(r["rss"] for r in rows),
                       median_output_bytes=median(r["size"] for r in rows),
                       paired_ratio=median(ratios), native_wins=sum(r > 1 for r in ratios),
                       exit=rows[0]["exit"], sha256=rows[0]["sha256"])


if __name__ == "__main__":
    data = list(summarize(sys.argv[1:]))
    if not data:
        sys.exit("usage: summary.py results.jsonl [more.jsonl ...]")
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys())
    writer.writeheader()
    writer.writerows(data)
