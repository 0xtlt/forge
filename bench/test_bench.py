#!/usr/bin/env python3
"""Unit tests for bench/bench.py (zero external dependencies)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

BENCH_PATH = Path(__file__).resolve().with_name("bench.py")
_SPEC = importlib.util.spec_from_file_location("forge_bench", BENCH_PATH)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules["forge_bench"] = bench
_SPEC.loader.exec_module(bench)


class ShardPartitionTests(unittest.TestCase):
    def test_500_items_across_10_shards_complete_disjoint_deterministic(self) -> None:
        items = [{"rank": i + 1, "name": f"crate-{i + 1:03d}"} for i in range(500)]
        shards_a = [bench.shard_items(items, i, 10) for i in range(1, 11)]
        shards_b = [bench.shard_items(items, i, 10) for i in range(1, 11)]
        self.assertEqual(shards_a, shards_b)
        for s in shards_a:
            self.assertEqual(len(s), 50)
        flat_ranks = [item["rank"] for s in shards_a for item in s]
        self.assertEqual(len(flat_ranks), 500)
        self.assertEqual(len(set(flat_ranks)), 500)
        self.assertEqual(set(flat_ranks), set(range(1, 501)))

    def test_500_items_across_non_divisor_shards(self) -> None:
        items = list(range(500))
        shards = [bench.shard_items(items, i, 7) for i in range(1, 8)]
        sizes = [len(s) for s in shards]
        self.assertEqual(sum(sizes), 500)
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        flat = [x for s in shards for x in s]
        self.assertEqual(sorted(flat), items)

    def test_shards_more_than_items(self) -> None:
        items = ["a", "b", "c"]
        shards = [bench.shard_items(items, i, 10) for i in range(1, 11)]
        self.assertEqual(shards[0], ["a"])
        self.assertEqual(shards[1], ["b"])
        self.assertEqual(shards[2], ["c"])
        for empty in shards[3:]:
            self.assertEqual(empty, [])

    def test_parse_shard_spec_validation(self) -> None:
        self.assertEqual(bench.parse_shard_spec("1/10"), (1, 10))
        self.assertEqual(bench.parse_shard_spec(" 10 / 10 "), (10, 10))
        for bad in ("0/10", "11/10", "1/0", "-1/5", "abc", "1/2/3", ""):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                bench.parse_shard_spec(bad)


class GitRefValidationTests(unittest.TestCase):
    def test_valid_refs(self) -> None:
        valid = [
            "HEAD",
            "main",
            "v0.1.3",
            "v1.2.3-rc.1",
            "origin/main",
            "feat/unified-bench-and-ci",
            "350e754a8bc9",
            "HEAD~1",
            "HEAD^2",
            "refs/tags/v0.1.3",
        ]
        for ref in valid:
            self.assertEqual(bench.validate_git_ref(ref), ref)

    def test_rejects_option_and_command_injection(self) -> None:
        malicious = [
            "",
            "-n",
            "--upload-pack=sh -c id",
            "--exec=evil",
            "main; rm -rf /",
            "main && id",
            "$(whoami)",
            "`id`",
            "../etc/passwd",
            "a..b",
            "HEAD@{1}",
            "refs/heads/foo.lock",
            "refs/heads/foo/",
            "refs/heads/foo.",
            "foo//bar",
            "foo bar",
            "foo\nbar",
            "foo\x00bar",
            "https://evil.com/repo.git",
            "origin:main",
        ]
        for bad in malicious:
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                bench.validate_git_ref(bad)


class FallbackParsingAndErrorExtractionTests(unittest.TestCase):
    def test_parse_multiple_fallback_formats_and_dedup(self) -> None:
        stderr = "\n".join(
            [
                "\x1b[33mforge: warning: the Forge backend cannot compile `ring` yet (inline assembly): using LLVM for that crate and continuing the build\x1b[0m",
                "forge: warning: the Forge backend panicked on `weird_crate` (unsupported intrinsic): using LLVM for that crate and continuing the build",
                "forge: warning: the Forge backend cannot compile `ring` yet (inline assembly) in an earlier build: `ring` is compiled with LLVM",
                "forge: warning: the proc-macro `bad_macro`, compiled by the Forge backend, failed to load: using LLVM for it and for the host libraries it links, and continuing the build",
                "forge: 4 units from the store, 12 compiled (10 added to the store)",
            ]
        )
        fb = bench.parse_forge_fallbacks(stderr)
        self.assertEqual(fb["count"], 3)
        self.assertFalse(fb["whole_build_fallback"])
        names = [c["crate"] for c in fb["crates"]]
        self.assertEqual(names, ["ring", "weird_crate", "bad_macro"])
        self.assertEqual(fb["crates"][0]["reason"], "inline assembly")
        self.assertEqual(fb["crates"][1]["reason"], "unsupported intrinsic")

    def test_parse_whole_build_fallback(self) -> None:
        stderr = (
            "forge: warning: the Forge plugin is missing: compiling everything with LLVM "
            "(`forge doctor` says what is wrong, `forge setup` installs the plugin again)\n"
        )
        fb = bench.parse_forge_fallbacks(stderr)
        self.assertTrue(fb["whole_build_fallback"])
        self.assertEqual(fb["count"], 1)
        self.assertIn("plugin is missing", fb["whole_build_reason"])

    def test_parse_zero_fallbacks(self) -> None:
        stderr = "   Compiling synbench v0.1.0\n    Finished `release` profile in 1.20s\nforge: 0 units from the store, 12 compiled\n"
        fb = bench.parse_forge_fallbacks(stderr)
        self.assertEqual(fb["count"], 0)
        self.assertFalse(fb["whole_build_fallback"])
        self.assertEqual(fb["crates"], [])

    def test_extract_error_snippet_prioritizes_errors_and_truncates(self) -> None:
        raw = "\x1b[31merror[E0425]\x1b[0m: cannot find value `x` in this scope\n" + ("noise line\n" * 50) + "error: could not compile `demo`\n"
        snippet = bench.extract_error_snippet(raw, max_chars=120)
        self.assertIn("error[E0425]", snippet)
        self.assertIn("could not compile `demo`", snippet)
        self.assertNotIn("\x1b[", snippet)
        self.assertLessEqual(len(snippet), 120)


class MergeAndMarkdownReportTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.1.3", "ref": "v0.1.3", "sha": "aaaaaaaaaa111111", "tag": "v0.1.3"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "bbbbbbbbbb222222", "tag": None},
        }

    def test_merge_shards_and_suites_into_unified_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core_json = {
                "schema_version": 1,
                "generated_at": "2026-12-06T10:00:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "programs": {
                        "status": "ok",
                        "programs": [
                            {
                                "name": "nbody",
                                "status": "ok",
                                "identical_stdout": True,
                                "cargo": {"compiled": True, "compile_wall_s": 0.80, "binary_size_bytes": 500000, "runtime_median_s": 0.400, "output_matches_cargo": True},
                                "baseline": {"compiled": True, "compile_wall_s": 0.25, "binary_size_bytes": 420000, "runtime_median_s": 0.420, "output_matches_cargo": True},
                                "head": {"compiled": True, "compile_wall_s": 0.24, "binary_size_bytes": 410000, "runtime_median_s": 0.460, "output_matches_cargo": True},
                            }
                        ],
                    },
                    "realworld": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "identical_stdout": True,
                        "cargo": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.6, "noop_wall_s": 0.1, "binary_size_bytes": 2100000, "stripped_size_bytes": 1800000, "runtime_median_s": 0.20, "fallbacks": 0},
                        "baseline": {"status": "ok", "cold_wall_s": 2.4, "warm_wall_s": 0.28, "noop_wall_s": 0.04, "binary_size_bytes": 1650000, "stripped_size_bytes": 1400000, "runtime_median_s": 0.17, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 2.1, "warm_wall_s": 0.25, "noop_wall_s": 0.03, "binary_size_bytes": 1600000, "stripped_size_bytes": 1380000, "runtime_median_s": 0.16, "fallbacks": 0},
                    },
                },
            }
            bun_json = {
                "schema_version": 1,
                "generated_at": "2026-12-06T10:05:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "bun": {
                        "status": "ok",
                        "bun_toolchain": "nightly-2026-11-01",
                        "cargo": {"status": "ok", "cold_wall_s": 420.0, "rust_rebuild_wall_s": 55.0, "relink_wall_s": 12.0, "stripped_size_bytes": 95_000_000, "rust_text_size_bytes": 14_000_000, "fallbacks": 0, "startup_median_s": 0.008, "bun_build_median_s": 0.040, "bun_build_identical": True, "archive_mode_0700": {"status": "pass"}},
                        "baseline": {"status": "ok", "cold_wall_s": 340.0, "rust_rebuild_wall_s": 25.0, "relink_wall_s": 11.0, "stripped_size_bytes": 89_000_000, "rust_text_size_bytes": 11_000_000, "fallbacks": 1, "startup_median_s": 0.008, "bun_build_median_s": 0.041, "bun_build_identical": True, "archive_mode_0700": {"status": "fail"}},
                        "head": {"status": "ok", "cold_wall_s": 330.0, "rust_rebuild_wall_s": 22.0, "relink_wall_s": 10.5, "stripped_size_bytes": 88_000_000, "rust_text_size_bytes": 10_500_000, "fallbacks": 0, "startup_median_s": 0.0078, "bun_build_median_s": 0.039, "bun_build_identical": True, "archive_mode_0700": {"status": "pass"}},
                    }
                },
            }
            shard1_json = {
                "schema_version": 1,
                "generated_at": "2026-12-06T10:10:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "top500": {
                        "status": "ok",
                        "top_n": 4,
                        "shard": "1/2",
                        "crates": [
                            {"rank": 1, "name": "serde", "version": "1.0.200", "status": "tested", "cargo": {"passed": True, "wall_s": 4.0}, "baseline": {"passed": False, "wall_s": 3.0, "fallbacks": 0, "error": "ice"}, "head": {"passed": True, "wall_s": 2.0, "fallbacks": 0, "error": None}},
                            {"rank": 3, "name": "winapi", "version": "0.3.9", "status": "skipped_host", "cargo": {"passed": False, "wall_s": 0.5, "error": "windows only"}, "baseline": None, "head": None},
                        ],
                    }
                },
            }
            shard2_json = {
                "schema_version": 1,
                "generated_at": "2026-12-06T10:11:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "top500": {
                        "status": "ok",
                        "top_n": 4,
                        "shard": "2/2",
                        "crates": [
                            {"rank": 2, "name": "tokio", "version": "1.40.0", "status": "tested", "cargo": {"passed": True, "wall_s": 10.0}, "baseline": {"passed": True, "wall_s": 5.0, "fallbacks": 0}, "head": {"passed": False, "wall_s": 5.2, "fallbacks": 0, "error": "boom"}},
                            {"rank": 4, "name": "regex", "version": "1.11.0", "status": "tested", "cargo": {"passed": True, "wall_s": 6.0}, "baseline": {"passed": True, "wall_s": 3.0, "fallbacks": 1}, "head": {"passed": True, "wall_s": 2.5, "fallbacks": 0}},
                        ],
                    }
                },
            }

            for fname, payload in (
                ("core.json", core_json),
                ("bun.json", bun_json),
                ("shard1.json", shard1_json),
                ("shard2.json", shard2_json),
            ):
                (root / fname).write_text(json.dumps(payload), encoding="utf-8")

            out_json = root / "combined.json"
            out_md = root / "summary.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bench.main(
                    [
                        "--merge",
                        str(root),
                        "--max-regression",
                        "5.0",
                        "--fail-on-regression",
                        "--json",
                        str(out_json),
                        "--markdown",
                        str(out_md),
                    ]
                )

            # Should fail because nbody runtime regressed +9.5% and tokio build failed.
            self.assertEqual(rc, 2)
            combined = json.loads(out_json.read_text(encoding="utf-8"))
            md = out_md.read_text(encoding="utf-8")

            top_summary = combined["suites"]["top500"]["summary"]
            self.assertEqual(top_summary["total_tested"], 4)
            self.assertEqual(top_summary["host_compatible"], 3)
            self.assertEqual(top_summary["skipped_host"], 1)
            self.assertEqual(len(top_summary["newly_fixed"]), 1)
            self.assertEqual(top_summary["newly_fixed"][0]["name"], "serde")
            self.assertEqual(len(top_summary["fallback_fixed"]), 1)
            self.assertEqual(top_summary["fallback_fixed"][0]["name"], "regex")
            self.assertEqual(len(top_summary["regressed"]), 1)
            self.assertEqual(top_summary["regressed"][0]["name"], "tokio")

            # Verify Markdown sections and key values.
            self.assertIn("forge v0.1.3", md)
            self.assertIn("forge HEAD", md)
            self.assertIn("nbody", md)
            self.assertIn(":warning:", md)
            self.assertIn("Bun.Archive", md)
            self.assertIn("Regressed Crates (1)", md)
            self.assertIn("`tokio`", md)
            self.assertIn("Newly fixed builds (1)", md)
            self.assertIn("`serde@1.0.200`", md)
            self.assertIn("Fallbacks eliminated (1)", md)

    def test_merge_multiple_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tgt in ("x86_64-unknown-linux-gnu", "aarch64-apple-darwin"):
                payload = {
                    "schema_version": 1,
                    "generated_at": "2026-12-06T10:00:00Z",
                    "host": {"target": tgt},
                    "refs": self._base_refs(),
                    "config": {"max_regression_pct": 5.0},
                    "suites": {
                        "realworld": {
                            "status": "ok",
                            "toolchain": "nightly-2026-11-13",
                            "identical_stdout": True,
                            "cargo": {"status": "ok", "cold_wall_s": 4.0, "warm_wall_s": 0.5, "noop_wall_s": 0.1, "binary_size_bytes": 1000, "fallbacks": 0},
                            "baseline": {"status": "ok", "cold_wall_s": 2.0, "warm_wall_s": 0.25, "noop_wall_s": 0.04, "binary_size_bytes": 900, "fallbacks": 0},
                            "head": {"status": "ok", "cold_wall_s": 1.9, "warm_wall_s": 0.24, "noop_wall_s": 0.04, "binary_size_bytes": 890, "fallbacks": 0},
                        }
                    },
                }
                (root / f"{tgt}.json").write_text(json.dumps(payload), encoding="utf-8")

            combined = bench.merge_reports(bench.discover_merge_files([str(root)]), max_regression_pct=5.0)
            self.assertEqual(set(combined["targets"].keys()), {"x86_64-unknown-linux-gnu", "aarch64-apple-darwin"})
            self.assertEqual(combined["regressions"], [])
            md = bench.render_markdown(combined)
            self.assertIn("## Target: `x86_64-unknown-linux-gnu`", md)
            self.assertIn("## Target: `aarch64-apple-darwin`", md)
            self.assertIn("No regressions above threshold", md)


class CleanupAndEnvironmentTests(unittest.TestCase):
    def test_cleanup_directory_reports_exact_bytes_and_removes_readonly_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "ephemeral-target"
            nested = target / "release" / "deps"
            nested.mkdir(parents=True)
            f1 = nested / "a.bin"
            f2 = nested / "b.bin"
            f1.write_bytes(b"x" * 1024)
            f2.write_bytes(b"y" * 2048)
            os.chmod(f2, stat.S_IRUSR)
            freed = bench.cleanup_directory(target)
            self.assertEqual(freed, 3072)
            self.assertFalse(target.exists())
            # Calling again on missing path returns 0 cleanly.
            self.assertEqual(bench.cleanup_directory(target), 0)

    def test_clean_base_env_prepends_cargo_bin_and_strips_wrappers(self) -> None:
        with patch.dict(
            os.environ,
            {
                "PATH": "/usr/local/bin:/usr/bin",
                "RUSTC_WRAPPER": "mbx",
                "RUSTFLAGS": "-Ctarget-cpu=native",
                "CARGO_TARGET_DIR": "/some/global/target",
                "CARGO_BUILD_BUILD_DIR": "/some/global/build",
                "FORGE_HOME": "/should/be/stripped",
            },
            clear=False,
        ):
            env = bench.clean_base_env({"FORGE_HOME": "/tmp/isolated"})
            expected_first = str(Path.home() / ".cargo" / "bin")
            self.assertEqual(env["PATH"].split(os.pathsep)[0], expected_first)
            self.assertNotIn("RUSTC_WRAPPER", env)
            self.assertNotIn("RUSTFLAGS", env)
            self.assertNotIn("CARGO_TARGET_DIR", env)
            self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
            self.assertEqual(env["FORGE_HOME"], "/tmp/isolated")

    def test_main_cleans_temp_workdir_on_error(self) -> None:
        created_dirs: list[Path] = []
        orig_mkdtemp = tempfile.mkdtemp

        def tracking_mkdtemp(*args, **kwargs):
            d = orig_mkdtemp(*args, **kwargs)
            created_dirs.append(Path(d))
            return d

        err_buf = io.StringIO()
        with (
            patch.object(tempfile, "mkdtemp", side_effect=tracking_mkdtemp),
            patch.object(bench, "build_forge_artifacts", side_effect=RuntimeError("boom")),
            redirect_stderr(err_buf),
        ):
            with self.assertRaises(RuntimeError):
                bench.main(["--build-only-to", "/tmp/unused", "--ref", "HEAD"])
        self.assertEqual(len(created_dirs), 1)
        self.assertFalse(created_dirs[0].exists())
        self.assertIn("cleaned temp workdir", err_buf.getvalue())

    def test_patch_bun_rust_scripts_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bun_root = Path(tmp)
            rust_ts = bun_root / "scripts" / "build" / "rust.ts"
            units_ts = bun_root / "scripts" / "build" / "rust" / "units.ts"
            rust_ts.parent.mkdir(parents=True)
            units_ts.parent.mkdir(parents=True)
            rust_ts.write_text("export function buildRust() {}\n", encoding="utf-8")
            units_ts.write_text("export const units = [{ name: 'lolhtml', rustflags: [] }];\n", encoding="utf-8")

            first = bench.patch_bun_rust_scripts(bun_root)
            self.assertEqual(len(first["patched_files"]), 2)
            self.assertIn("BUN_RUST_CODEGEN_BACKEND", rust_ts.read_text(encoding="utf-8"))
            self.assertIn("BUN_RUST_LLVM_CRATES", units_ts.read_text(encoding="utf-8"))

            second = bench.patch_bun_rust_scripts(bun_root)
            self.assertEqual(second["patched_files"], [])

    def test_validate_suite_list_and_bun_crate_detection(self) -> None:
        self.assertEqual(bench.validate_suite_list("all"), list(bench.ALL_SUITES))
        self.assertEqual(bench.validate_suite_list("core"), list(bench.FAST_SUITES))
        self.assertEqual(bench.validate_suite_list("external"), ["laravel", "freya"])
        self.assertEqual(bench.validate_suite_list("programs,bun,top500"), ["programs", "bun", "top500"])
        with self.assertRaises(ValueError):
            bench.validate_suite_list("programs,nonexistent")
        self.assertEqual(bench.detect_bun_failing_crate("error: could not compile `lol_html` (lib)"), "lol_html")
        self.assertIsNone(bench.detect_bun_failing_crate("all good"))

    def test_interleaved_runtime_order_and_mismatch_detection(self) -> None:
        call_order: list[str] = []

        def fake_run_timed(cmd, **_kwargs):
            label = Path(cmd[0]).name
            call_order.append(label)
            out = "42\n" if label != "head" else "43\n"
            return {"returncode": 0, "timed_out": False, "wall_s": 0.1, "cpu_s": 0.1, "stdout": out, "stderr": ""}

        bins = {"cargo": Path("/fake/cargo"), "baseline": Path("/fake/baseline"), "head": Path("/fake/head")}
        with patch.object(bench, "run_timed", side_effect=fake_run_timed):
            res = bench.interleaved_runtime(bins, [], runs=3)

        self.assertEqual(
            call_order,
            ["cargo", "baseline", "head", "baseline", "head", "cargo", "head", "cargo", "baseline"],
        )
        self.assertFalse(res["identical_stdout"])
        self.assertTrue(res["runs"]["baseline"]["output_matches_cargo"])
        self.assertFalse(res["runs"]["head"]["output_matches_cargo"])

    def test_load_prebuilt_bundle_reads_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "bin").mkdir()
            (root / "backend" / "nightly-2026-11-13").mkdir(parents=True)
            (root / "bin" / "forge").write_text("#!/bin/sh\n", encoding="utf-8")
            p_name = bench.plugin_filename()
            (root / "backend" / "nightly-2026-11-13" / p_name).write_bytes(b"elf")
            manifest = {
                "ref": "v0.1.3",
                "label": "v0.1.3",
                "git_sha": "1234567890",
                "forge_bin": "bin/forge",
                "plugins": {"nightly-2026-11-13": f"backend/nightly-2026-11-13/{p_name}"},
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            bundle = bench.load_prebuilt_bundle(root)
            self.assertEqual(bundle["manifest"]["ref"], "v0.1.3")
            self.assertEqual(bench.resolve_plugin_for_tc(bundle, "nightly-2026-11-13"), root / "backend" / "nightly-2026-11-13" / p_name)


if __name__ == "__main__":
    unittest.main()
