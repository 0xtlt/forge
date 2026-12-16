"""Run with python -I bench/test_worktree_cache.py (also on embedded Windows Python)."""
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


cache = runpy.run_path(str(Path(__file__).with_name("worktree_cache.py")))


class WorktreeCacheTest(unittest.TestCase):
    def test_counts_and_cleans_deep_registry_paths(self):
        def fixture(work, *_):
            cargo = work / "cargo"
            source = cache["filesystem_path"](cargo / "registry" / ("a" * 120) / ("b" * 120))
            source.mkdir(parents=True)
            (source / "lib.rs").write_bytes(b"abcd")
            self.assertEqual(cache["tree_bytes"](cargo), 4)
            return {}

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for binary in cache["binaries"](root):
                binary.touch()
            argv = ["worktree_cache.py", "--before", name, "--after", name]
            for checkout in ("first", "second"):
                path = root / checkout
                path.mkdir()
                (path / "Cargo.toml").touch()
                argv.extend(["--" + checkout, str(path)])
            work = root / "work"
            argv.extend(["--work", str(work), "--runs", "1", "--", "build"])
            main = cache["main"]
            with patch.object(sys, "argv", argv), patch.dict(main.__globals__, measure=fixture):
                main()
            self.assertEqual(list(work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
