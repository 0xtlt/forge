#!/usr/bin/env python3
"""Build a typed projection and a JSON array of the original event objects."""
from pathlib import Path
import collections
import gzip
import hashlib
import json
import sys
import urllib.request

URL = "https://data.gharchive.org/2026-01-01-0.json.gz"
SHA256 = "03852a01ab2fbf2196e918351eae0c9b42a477ea0638a02890e28fdff7d109c8"
FIELDS = ["id", "type", "created_at"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    source = root / URL.rsplit("/", 1)[1]
    if not source.exists():
        urllib.request.urlretrieve(URL, source)
    if digest(source) != SHA256:
        raise ValueError(f"unexpected archive hash for {source}")
    full = root / "full.json"
    projected = root / "projected.json"
    ndjson = root / "events.ndjson"
    lengths = {k: collections.Counter() for k in FIELDS}
    types = collections.Counter()
    with gzip.open(source, "rb") as f, full.open("wb") as all_rows, \
            projected.open("wb") as rows, ndjson.open("wb") as lines:
        all_rows.write(b"[")
        rows.write(b"[")
        for i, line in enumerate(f):
            event = json.loads(line)
            row = {key: event[key] for key in FIELDS}
            for k, v in row.items():
                lengths[k][len(v.encode())] += 1
            types[row["type"]] += 1
            if i:
                rows.write(b",")
                all_rows.write(b",")
            rows.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
            all_rows.write(line.rstrip(b"\r\n"))
            lines.write(line)
        rows.write(b"]")
        all_rows.write(b"]")
    if types.total() != 137019:
        raise ValueError("unexpected record count")
    return {"url": URL, "events": types.total(), "lengths": lengths, "types": types,
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                      for p in (source, full, projected, ndjson)}}


if __name__ == "__main__":
    print(json.dumps(prepare(Path(sys.argv[1])), indent=2, sort_keys=True))
