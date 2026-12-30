#!/usr/bin/env python3
"""Perturb the reference projection and count allocations, keeping equality checks."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, required=True, help="directory with projected.json")
parser.add_argument("--work", type=Path, required=True, help="retained run.py work directory")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
source = (args.data / "projected.json").read_bytes()
assert hashlib.sha256(source).hexdigest() == "2a53f1b52e4c1045702afb0c4e6c02ddd0dd570f292eda97b296d6643e78c376"


def encoded(rows):
    return json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()


def variants():
    rows = json.loads(source)
    assert len(rows) == 137019
    yield "original", source, source
    yield "reordered", encoded([dict(reversed(x.items())) for x in rows]), source
    yield "escaped-id", re.sub(rb'"id":"([0-9])', lambda m: br'"id":"\u003' + m[1], source), source
    for name in ("inline-23", "shared-24", "alternating-24", "distinct-24"):
        for i, row in enumerate(rows):
            row["type"] = {
                "inline-23": "x" * 23,
                "shared-24": "x" * 24,
                "alternating-24": "x" * 23 + str(i % 2),
                "distinct-24": f"{i:024d}",
            }[name]
        doc = encoded(rows)
        yield name, doc, doc
        if name == "inline-23":
            yield "escaped-23", doc.replace(b"x" * 23, br"\u0078" * 23), doc
            # 19 ASCII bytes and one Unicode scalar occupy 23 UTF-8 bytes.
            yield ("surrogate-23", doc.replace(b"x" * 23, b"x" * 19 + br"\uD83C\uDF0D"),
                   doc.replace(b"x" * 23, b"x" * 19 + "🌍".encode()))


caps = {"original": 3, "reordered": 3, "escaped-id": 3, "inline-23": 2, "escaped-23": 2,
        "surrogate-23": 2, "shared-24": 3, "alternating-24": 4, "distinct-24": 137021}
with tempfile.TemporaryDirectory() as work, args.out.open("w", newline="") as file:
    scratch = Path(work)
    doc, ref = scratch / "input.json", scratch / "reference.json"
    csvout = csv.writer(file)
    csvout.writerow(["input", "tool", "case", "iteration", "input_bytes", "decode_total",
                     "encode_total", "decode_live_bytes", "encode_live_bytes"])
    for name, actual, expect in variants():
        if name == "escaped-id":
            assert actual.count(br"\u00") == 137019
        doc.write_bytes(actual)
        ref.write_bytes(expect)
        for tool in ("cargo", "forge"):
            for case in ("std-compact", "serde-owned"):
                exe = args.work / "runtime" / case / (tool + "-count")
                stdout = subprocess.check_output([exe, doc, ref, "slice", "2"], text=True)
                values = [list(map(int, row.split(","))) for row in stdout.splitlines()]
                assert len(values) == 3 and len({tuple(row[1:]) for row in values}) == 1
                for i, a, r, ea, er, dbytes, ebytes in values:
                    csvout.writerow([name, tool, case, i, len(actual), a+r, ea+er, dbytes, ebytes])
                if case == "std-compact" and a + r > caps[name]:
                    raise ValueError(f"{name}: {a + r} calls exceeded {caps[name]}")
                print(name, tool, case, a+r, ea+er, flush=True)
