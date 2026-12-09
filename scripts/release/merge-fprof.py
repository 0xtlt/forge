#!/usr/bin/env python3
"""Merge one or more Forge `.fprof` profile files into a single canonical `.fprof`.

Collapsing per-process training `.fprof` files into one canonical file keeps
`FORGE_PGO_USE` fast and small during Stage 2-use builds while validating every
input file's header, metadata CRC32, counter length, and FNV-1a trailer.
"""

from __future__ import annotations

import array
import os
import struct
import sys
import zlib
from pathlib import Path

FPROF_MAGIC = b"FGPR"
FPROF_VERSION = 1
FPROF_HEADER_SIZE = 24
FPROF_TRAILER_MAGIC = 0x4647_5052_454E_4431
FPROF_TRAILER_SIZE = 16
FNV1A_OFFSET_BASIS = 0xCBF2_9CE4_8422_2325
FNV1A_PRIME = 0x0000_0100_0000_01B3
U64_MAX = (1 << 64) - 1
NEEDS_BYTESWAP = sys.byteorder != "little"


def fnv1a_u64(words: array.array) -> int:
    h = FNV1A_OFFSET_BASIS
    prime = FNV1A_PRIME
    mask = U64_MAX
    for w in words:
        h = ((h ^ w) * prime) & mask
    return h


def parse_fprof_raw(data: bytes, label: str) -> tuple[int, int, bytes, array.array]:
    """Validate a `.fprof` blob and return `(num_funcs, meta_crc, meta_bytes, counters)`."""
    if len(data) < FPROF_HEADER_SIZE + FPROF_TRAILER_SIZE:
        raise ValueError(f"{label}: truncated profile ({len(data)} bytes)")
    if data[:4] != FPROF_MAGIC:
        raise ValueError(f"{label}: invalid magic {data[:4]!r} (expected {FPROF_MAGIC!r})")

    version, num_funcs, total_counters, meta_len, meta_crc = struct.unpack_from("<IIIII", data, 4)
    if version != FPROF_VERSION:
        raise ValueError(f"{label}: unsupported version {version} (expected {FPROF_VERSION})")

    meta_end = FPROF_HEADER_SIZE + meta_len
    counters_end = meta_end + total_counters * 8
    expected_len = counters_end + FPROF_TRAILER_SIZE
    if len(data) != expected_len:
        raise ValueError(f"{label}: size mismatch (got {len(data)}, expected {expected_len})")

    meta_bytes = data[FPROF_HEADER_SIZE:meta_end]
    actual_crc = zlib.crc32(meta_bytes) & 0xFFFF_FFFF
    if actual_crc != meta_crc:
        raise ValueError(f"{label}: metadata CRC32 mismatch ({actual_crc:#010x} != {meta_crc:#010x})")

    trailer_checksum, trailer_magic = struct.unpack_from("<QQ", data, counters_end)
    if trailer_magic != FPROF_TRAILER_MAGIC:
        raise ValueError(f"{label}: invalid trailer magic {trailer_magic:#018x}")

    counters = array.array("Q")
    counters.frombytes(data[meta_end:counters_end])
    if NEEDS_BYTESWAP:
        counters.byteswap()
    actual_checksum = fnv1a_u64(counters)
    if actual_checksum != trailer_checksum:
        raise ValueError(
            f"{label}: counter FNV-1a mismatch ({actual_checksum:#018x} != {trailer_checksum:#018x})"
        )

    return num_funcs, meta_crc, meta_bytes, counters


def parse_metadata(num_funcs: int, meta_bytes: bytes, total_counters: int, label: str) -> list[tuple[bytes, int, int, int, int]]:
    """Decode function metadata records as `(name_bytes, cfg_hash, num_blocks, num_counters, counter_offset)`."""
    records: list[tuple[bytes, int, int, int, int]] = []
    off = 0
    end = len(meta_bytes)
    for idx in range(num_funcs):
        if off + 24 > end:
            raise ValueError(f"{label}: truncated metadata record {idx}")
        cfg_hash, num_blocks, num_counters, counter_offset, name_len = struct.unpack_from("<QIIII", meta_bytes, off)
        off += 24
        if off + name_len > end:
            raise ValueError(f"{label}: truncated function name at record {idx}")
        if counter_offset + num_counters > total_counters:
            raise ValueError(f"{label}: counter range out of bounds at record {idx}")
        name_bytes = meta_bytes[off : off + name_len]
        off += name_len
        records.append((name_bytes, cfg_hash, num_blocks, num_counters, counter_offset))
    if off != end:
        raise ValueError(f"{label}: trailing {end - off} bytes in metadata table")
    return records


def add_counters_saturating(dst: array.array, src: array.array) -> None:
    mask = U64_MAX
    for i, v in enumerate(src):
        if v:
            s = dst[i] + v
            dst[i] = mask if s > mask else s


def merge_profiles(inputs: list[Path], output: Path) -> dict[str, int]:
    """Merge `.fprof` files from `inputs` into `output` atomically and return stats."""
    if not inputs:
        raise ValueError("no .fprof input files found")

    # Fast path: group files sharing identical module metadata so repeated runs
    # of the same instrumented binary only parse metadata once.
    groups: dict[tuple[int, int, int, int], list[tuple[bytes, array.array, str]]] = {}
    files_merged = 0
    for path in sorted(inputs):
        data = path.read_bytes()
        num_funcs, meta_crc, meta_bytes, counters = parse_fprof_raw(data, str(path))
        gkey = (num_funcs, len(counters), len(meta_bytes), meta_crc)
        bucket = groups.setdefault(gkey, [])
        for existing_meta, existing_counters, _existing_label in bucket:
            if existing_meta == meta_bytes:
                add_counters_saturating(existing_counters, counters)
                break
        else:
            bucket.append((meta_bytes, counters, str(path)))
        files_merged += 1

    # Merge across distinct modules by canonical `(name, cfg_hash)`.
    merged: dict[tuple[bytes, int], tuple[int, array.array]] = {}
    for (num_funcs, total_counters, _meta_len, _meta_crc), bucket in groups.items():
        for meta_bytes, counters, label in bucket:
            records = parse_metadata(num_funcs, meta_bytes, total_counters, label)
            for name_bytes, cfg_hash, num_blocks, num_counters, counter_offset in records:
                key = (name_bytes, cfg_hash)
                c_slice = counters[counter_offset : counter_offset + num_counters]
                prev = merged.get(key)
                if prev is None:
                    merged[key] = (num_blocks, array.array("Q", c_slice))
                elif prev[0] == num_blocks and len(prev[1]) == num_counters:
                    add_counters_saturating(prev[1], c_slice)

    sorted_keys = sorted(merged.keys())
    meta_parts: list[bytes] = []
    out_counters = array.array("Q")
    hot_funcs = 0
    total_count_sum = 0
    for name_bytes, cfg_hash in sorted_keys:
        num_blocks, c_arr = merged[(name_bytes, cfg_hash)]
        fn_sum = sum(c_arr)
        if fn_sum > 0:
            hot_funcs += 1
            total_count_sum += fn_sum
        meta_parts.append(struct.pack("<QIIII", cfg_hash, num_blocks, len(c_arr), len(out_counters), len(name_bytes)))
        meta_parts.append(name_bytes)
        out_counters.extend(c_arr)

    meta_blob = b"".join(meta_parts)
    meta_crc = zlib.crc32(meta_blob) & 0xFFFF_FFFF
    header = struct.pack(
        "<4sIIIII",
        FPROF_MAGIC,
        FPROF_VERSION,
        len(sorted_keys),
        len(out_counters),
        len(meta_blob),
        meta_crc,
    )
    checksum = fnv1a_u64(out_counters)
    if NEEDS_BYTESWAP:
        out_counters.byteswap()
    trailer = struct.pack("<QQ", checksum, FPROF_TRAILER_MAGIC)

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(header)
            fh.write(meta_blob)
            fh.write(out_counters.tobytes())
            fh.write(trailer)
        os.replace(tmp, output)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    return {
        "files_merged": files_merged,
        "funcs": len(sorted_keys),
        "hot_funcs": hot_funcs,
        "counters": len(out_counters),
        "total_count_sum": total_count_sum,
        "bytes": output.stat().st_size,
    }


def collect_inputs(in_dir: Path) -> list[Path]:
    if in_dir.is_file():
        return [in_dir]
    if not in_dir.is_dir():
        raise ValueError(f"input path does not exist: {in_dir}")
    found: list[Path] = []
    tmp_leftovers: list[Path] = []

    def walk(directory: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.name.startswith(".tmp-"):
                tmp_leftovers.append(entry)
            elif entry.is_dir() and not entry.is_symlink():
                walk(entry)
            elif entry.is_file() and entry.suffix == ".fprof":
                found.append(entry)

    walk(in_dir)
    if tmp_leftovers:
        names = [str(p.relative_to(in_dir)) for p in tmp_leftovers]
        raise ValueError(f"found incomplete temporary profile files in {in_dir}: {names}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write(f"usage: {argv[0]} <input-dir-or-file> <output.fprof>\n")
        return 2
    in_path = Path(argv[1])
    out_path = Path(argv[2])
    inputs = collect_inputs(in_path)
    stats = merge_profiles(inputs, out_path)
    if stats["funcs"] == 0 or stats["hot_funcs"] == 0:
        sys.stderr.write(
            f"merge-fprof: merged profile has no hot functions ({stats['hot_funcs']}/{stats['funcs']})\n"
        )
        return 1
    print(
        f"merge-fprof: merged {stats['files_merged']} file(s) -> {out_path} "
        f"({stats['bytes']} bytes, {stats['funcs']} fns, {stats['hot_funcs']} hot, "
        f"{stats['counters']} counters)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
