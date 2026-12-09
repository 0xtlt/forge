#!/usr/bin/env python3
"""Unit tests for scripts/release/merge-fprof.py."""

from __future__ import annotations

import array
import importlib.util
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent / "merge-fprof.py"
SPEC = importlib.util.spec_from_file_location("merge_fprof", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
merge_fprof = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(merge_fprof)


def make_fprof(records: list[tuple[bytes, int, int, list[int]]]) -> bytes:
    meta_parts: list[bytes] = []
    counters = array.array("Q")
    for name, cfg_hash, num_blocks, vals in records:
        meta_parts.append(struct.pack("<QIIII", cfg_hash, num_blocks, len(vals), len(counters), len(name)))
        meta_parts.append(name)
        counters.extend(vals)
    meta = b"".join(meta_parts)
    crc = zlib.crc32(meta) & 0xFFFF_FFFF
    hdr = struct.pack(
        "<4sIIIII",
        merge_fprof.FPROF_MAGIC,
        merge_fprof.FPROF_VERSION,
        len(records),
        len(counters),
        len(meta),
        crc,
    )
    chk = merge_fprof.fnv1a_u64(counters)
    if merge_fprof.NEEDS_BYTESWAP:
        counters.byteswap()
    trailer = struct.pack("<QQ", chk, merge_fprof.FPROF_TRAILER_MAGIC)
    return hdr + meta + counters.tobytes() + trailer


class MergeFprofTests(unittest.TestCase):
    def test_merges_same_and_distinct_modules_with_saturation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "a.fprof"
            p2 = root / "b.fprof"
            p3 = root / "c.fprof"
            out = root / "out" / "merged.fprof"

            p1.write_bytes(make_fprof([(b"fn_hot", 0x11, 3, [10, merge_fprof.U64_MAX - 2]), (b"fn_cold", 0x22, 2, [0])]))
            p2.write_bytes(make_fprof([(b"fn_hot", 0x11, 3, [5, 10]), (b"fn_cold", 0x22, 2, [0])]))
            p3.write_bytes(make_fprof([(b"fn_other", 0x33, 4, [7, 8])]))

            stats = merge_fprof.merge_profiles([p1, p2, p3], out)
            self.assertEqual(stats["files_merged"], 3)
            self.assertEqual(stats["funcs"], 3)
            self.assertEqual(stats["hot_funcs"], 2)
            self.assertEqual(stats["counters"], 5)

            num_funcs, _crc, meta, counters = merge_fprof.parse_fprof_raw(out.read_bytes(), str(out))
            recs = merge_fprof.parse_metadata(num_funcs, meta, len(counters), str(out))
            by_name = {
                name: list(counters[off : off + nc])
                for name, _h, _nb, nc, off in recs
            }
            self.assertEqual(by_name[b"fn_hot"], [15, merge_fprof.U64_MAX])
            self.assertEqual(by_name[b"fn_cold"], [0])
            self.assertEqual(by_name[b"fn_other"], [7, 8])

    def test_rejects_corrupt_crc_and_tmp_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = bytearray(make_fprof([(b"f", 1, 1, [1])]))
            raw[24] ^= 0xFF
            bad = root / "bad.fprof"
            bad.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "CRC32 mismatch"):
                merge_fprof.merge_profiles([bad], root / "out.fprof")

            bad.unlink()
            (root / ".tmp-partial").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "incomplete temporary"):
                merge_fprof.collect_inputs(root)

    def test_main_rejects_all_zero_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "zero.fprof"
            p.write_bytes(make_fprof([(b"cold_only", 1, 2, [0, 0])]))
            rc = merge_fprof.main(["merge-fprof.py", str(root), str(root / "merged.fprof")])
            self.assertEqual(rc, 1)

    def test_collects_profiles_from_subdirectories_like_the_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            top = root / "top.fprof"
            nested = root / "nested" / "deep" / "nested.fprof"
            nested.parent.mkdir(parents=True)
            top.write_bytes(make_fprof([(b"top_fn", 1, 1, [1])]))
            nested.write_bytes(make_fprof([(b"nested_fn", 2, 1, [2])]))
            (root / "nested" / "notes.txt").write_text("not a profile")
            self.assertEqual(sorted(merge_fprof.collect_inputs(root)), sorted([top, nested]))

    def test_rejects_temporary_profiles_in_subdirectories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "nested").mkdir()
            (root / "nested" / ".tmp-partial").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "incomplete temporary"):
                merge_fprof.collect_inputs(root)


if __name__ == "__main__":
    unittest.main()
