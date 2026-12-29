#!/usr/bin/env python3
"""Regenerate median tables from CSV without compiling or accessing the network."""
import collections
import csv
import json
from pathlib import Path
from statistics import median, quantiles
import sys


def grouped(path, keys):
    rows = collections.defaultdict(list)
    with path.open(newline="") as f:
        for record in csv.DictReader(f):
            if record["iteration"] != "0":
                rows[tuple(record[k] for k in keys)].append(record)
    return rows


def stable(rows, key):
    values = {row[key] for row in rows}
    if len(values) != 1:
        raise ValueError(f"{key} varied: {values}")
    return values.pop()


def quartiles(values):
    if len(values) == 1:
        return [round(values[0] / 1e6, 4)] * 2
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return [round(v / 1e6, 4) for v in (q1, q3)]


def summarize(out):
    files = json.loads((out / "corpus.json").read_text())["files"]
    if (out / "runtime.csv").exists():
        fields = ["input", "api", "tool", "case"]
        counts = grouped(out / "allocations.csv", fields)
        runs = grouped(out / "runtime.csv", fields)
        with (out / "runtime-medians.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields + ["n", "decode_total", "encode_total", "decode_ms", "encode_ms",
                                 "combined_ms", "decode_MB_s", "encode_MB_s",
                                 "decode_q1_ms", "decode_q3_ms", "encode_q1_ms", "encode_q3_ms",
                                 "decode_live_bytes", "encode_live_bytes"])
            for key, records in sorted(runs.items()):
                source = key[0] + ".json" if key[0] != "ndjson" else "events.ndjson"
                decodes = [int(r["decode_ns"]) for r in records]
                encodes = [int(r["encode_ns"]) for r in records]
                dec, enc = median(decodes), median(encodes)
                combined = median([a + b for a, b in zip(decodes, encodes)])
                w.writerow([*key, len(records), stable(counts[key], "decode_total"),
                            stable(counts[key], "encode_total"), round(dec / 1e6, 4),
                            round(enc / 1e6, 4), round(combined / 1e6, 4),
                            round(files[source]["bytes"] * 1000 / dec, 2),
                            round(files["projected.json"]["bytes"] * 1000 / enc, 2),
                            *quartiles(decodes), *quartiles(encodes),
                            stable(counts[key], "decode_live_bytes"), stable(counts[key], "encode_live_bytes")])
    if (out / "builds.csv").exists():
        fields = ["tool", "case", "stage"]
        runs = grouped(out / "builds.csv", fields)
        with (out / "build-medians.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields + ["n", "ms", "store_hits", "bytes", "stripped_bytes", "q1_ms", "q3_ms"])
            for key, records in sorted(runs.items()):
                values = [int(r["ns"]) for r in records]
                hits = sorted({r["store_hits"] for r in records})
                sizes = [median(int(r[k]) for r in records) if records[0][k] else ""
                         for k in ("bytes", "stripped_bytes")]
                w.writerow([*key, len(values), round(median(values) / 1e6, 4), "|".join(hits), *sizes, *quartiles(values)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
