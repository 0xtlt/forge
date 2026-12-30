#!/usr/bin/env python3
"""Unit tests for bench/bench.py (zero external dependencies)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import laravel_rust as chirper, stage2
else:
    import laravel_rust as chirper
    import stage2

BENCH_PATH = Path(__file__).resolve().with_name("bench.py")
_SPEC = importlib.util.spec_from_file_location("forge_bench", BENCH_PATH)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules["forge_bench"] = bench
_SPEC.loader.exec_module(bench)


class Stage2BenchmarkTests(unittest.TestCase):
    nightly = "nightly-2026-11-13"

    def test_native_build_plan_and_dispatch_inputs(self) -> None:
        for suite in stage2.DISPATCH_SUITES:
            expected = [self.nightly]
            if suite in ("all", "external", "rust-apps", "poquelin"):
                expected.append("1.101.0")
            self.assertEqual(stage2.toolchains(stage2.LINUX, suite, self.nightly), expected)
        self.assertEqual(stage2.toolchains(stage2.MACOS, "all", self.nightly), [self.nightly])
        with self.assertRaises(ValueError):
            stage2.toolchains("x86_64-pc-windows-msvc", "core", self.nightly)
        with self.assertRaises(ValueError):
            stage2.toolchains(stage2.LINUX, "core", "nightly")
        wf = (bench.ROOT / ".github/workflows/benchmark.yml").read_text(encoding="utf-8")
        self.assertNotIn("--build-only-to", wf)
        for line in wf.splitlines():
            if "--stable-toolchain " in line or "rustup toolchain install 1." in line:
                self.assertIn(bench.DEFAULT_STABLE_TOOLCHAIN, line)
        self.assertEqual(wf.count("--require-stage2-pgo"), wf.count("--baseline-bin-dir") + 1)

    def test_resolve_pins_release_without_local_tags_and_deduplicates_checkouts(self) -> None:
        head = "b" * 40
        other = "c" * 40
        inputs = {
            "INPUT_HEAD_REF": "HEAD", "INPUT_BASELINE_REF": stage2.RELEASE, "INPUT_SUITES": "core",
            "INPUT_TOP_CRATES": "500", "INPUT_MAX_REGRESSION_PCT": "5",
        }
        outputs = {}
        with (
            patch.dict(os.environ, inputs),
            patch.object(stage2, "output", side_effect=outputs.__setitem__),
            patch.object(stage2.bench, "resolve_git_sha", side_effect=lambda _, ref: {"HEAD": head, "other": other}[ref]),
            redirect_stdout(io.StringIO()),
        ):
            stage2.resolve()
            self.assertEqual(outputs, {"baseline_sha": stage2.RELEASE_SHA, "head_sha": head, "baseline_checkout": ""})
            os.environ["INPUT_BASELINE_REF"] = "other"
            stage2.resolve()
            self.assertEqual(outputs["baseline_checkout"], other)
            os.environ["INPUT_HEAD_REF"] = "other"
            stage2.resolve()
            self.assertEqual(outputs["baseline_checkout"], "")
            os.environ["INPUT_MAX_REGRESSION_PCT"] = "nan"
            with self.assertRaises(ValueError):
                stage2.resolve()

    def test_source_stage_checks_gates_and_exact_files(self) -> None:
        sha = "a" * 40
        tcs = [self.nightly, "1.100.1"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / stage2.SCRIPT
            script.parent.mkdir(parents=True)
            script.write_text("""#!/bin/sh
set -eu
[ "$TARGET" = x86_64-unknown-linux-gnu ]
[ -z "${CARGO_TARGET_DIR:-}" ]
if [ "$BUILD_FORGE_BIN" = 1 ]; then
    [ "$TOOLCHAIN" = nightly-2026-11-13 ]
    [ -z "${RUSTC_BOOTSTRAP:-}" ]
    [ "$FORGE_BUILD_SHA" = aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ]
    cat > "$OUT_DIR/forge" <<'CLI'
#!/bin/sh
[ "$1" = --forge-version ] || exit 1
echo 'forge bench (aaaaaaaaaaaa, bench channel)'
echo 'host x86_64-unknown-linux-gnu'
CLI
    echo 'pgo-gate: matched 15000/15000 fns (100.0%)'
else
    [ "$TOOLCHAIN" = 1.100.1 ]
    [ "$RUSTC_BOOTSTRAP" = 1 ]
fi
echo 'pgo-gate: matched 12500/12500 fns (100.0%)'
echo "$TOOLCHAIN" > "$OUT_DIR/librustc_codegen_forge.so"
""", encoding="utf-8")
            script.chmod(0o755)
            out = root / "dist"
            with (
                patch.object(stage2.bench, "resolve_git_sha", return_value=sha),
                patch.object(bench, "host_target_triple", return_value=stage2.LINUX),
                redirect_stdout(io.StringIO()),
            ):
                proof = stage2.stage(root, sha, stage2.LINUX, tcs, out)
                bundle = bench.load_prebuilt_bundle(out)
                self.assertEqual(bench.verify_stage2_bundle(bundle, tcs), proof)
                self.assertEqual(len(proof["pgo_matches"][self.nightly]), 2)
                self.assertEqual(len(proof["pgo_matches"]["1.100.1"]), 1)
                for path in (bundle["forge_bin"], *bundle["plugins"].values()):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        bench.verify_stage2_bundle(bundle, tcs)
                    path.write_bytes(original)
                with self.assertRaisesRegex(ValueError, "manifest"):
                    bench.verify_stage2_bundle(bundle, [self.nightly, "1.99.1"])
                del bundle["manifest"]["stage2_pgo"]
                with self.assertRaisesRegex(ValueError, "manifest"):
                    bench.verify_stage2_bundle(bundle, tcs)
                script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "gate"):
                    stage2.stage(root, sha, stage2.LINUX, tcs, root / "missing-gate")

    def test_release_stages_primary_and_versioned_backends(self) -> None:
        stable = bench.DEFAULT_STABLE_TOOLCHAIN
        plugin = bench.plugin_filename(stage2.LINUX)
        manifest = {
            "git_sha": stage2.RELEASE_SHA, "version": stage2.RELEASE, "channel": "stable",
            "target": stage2.LINUX, "rustc_toolchain": stable, "rustc_toolchains": [stable, self.nightly],
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            archive = out / "release.tar.gz"
            paths = ["bin/forge", f"backend/{stable}/{plugin}", f"backend/{self.nightly}/{plugin}"]
            for path in paths:
                (out / path).parent.mkdir(parents=True)
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in [
                    ("manifest.json", json.dumps(manifest).encode()), ("bin/forge", b"cli"),
                    (f"backend/{plugin}", b"stable"), (paths[2], b"nightly"),
                ]:
                    info = tarfile.TarInfo(f"./{name}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            with patch.dict(stage2.ARCHIVE_SHA256, {stage2.LINUX: bench.sha256_file(archive)}):
                stage2.unpack_release(archive, stage2.LINUX, out, paths)
                self.assertEqual([(out / p).read_bytes() for p in paths], [b"cli", b"stable", b"nightly"])
                with self.assertRaisesRegex(ValueError, "lacks"):
                    stage2.unpack_release(archive, stage2.LINUX, out, [f"backend/1.99.1/{plugin}"])

    def test_release_digest_checked_before_unpacking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "forge.tar.gz"
            archive.write_bytes(b"not a Forge release")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stage2.unpack_release(archive, stage2.MACOS, Path(td), ["bin/forge"])

    def test_merge_requires_build_provenance_for_each_shard_and_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            expected, files = {}, []
            for target, digest in ((stage2.LINUX, "a" * 64), (stage2.MACOS, "b" * 64)):
                proof = {
                    "sha": "c" * 40, "source": "build-stage2-pgo.sh", "sha256": {"bin/forge": digest},
                    "pgo_matches": {self.nightly: ["15000/15000", "12500/12500"]},
                }
                expected[target] = {"baseline": proof, "head": proof}
                report = {
                    "host": {"target": target, "stage2_pgo": expected[target]},
                    "refs": {role: {"sha": proof["sha"]} for role in ("baseline", "head")},
                    "suites": {},
                }
                files.append(Path(td) / f"{target}.json")
                files[-1].write_text(json.dumps(report), encoding="utf-8")
            md = bench.render_markdown(bench.merge_reports(files, expected_stage2=expected))
            self.assertEqual(md.count("## Stage 2 PGO"), 2)
            self.assertIn("a" * 64, md)
            self.assertIn("b" * 64, md)
            self.assertIn("15000/15000", md)
            bad = Path(td) / "bad-shard.json"
            bad.write_text(files[0].read_text().replace("a" * 64, "d" * 64))
            with self.assertRaisesRegex(ValueError, "provenance"):
                bench.merge_reports([*files, bad], expected_stage2=expected)
            with self.assertRaisesRegex(ValueError, "provenance"):
                bench.merge_reports(files, expected_stage2={})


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

    def test_parse_fallback_with_parentheses_in_reason(self) -> None:
        stderr = "\n".join(
            [
                "forge: warning: the Forge backend panicked on `unwrap_crate` (called `Option::unwrap()` on a `None` value): using LLVM for that crate and continuing the build",
                "forge: warning: the Forge backend cannot compile `asm_crate` yet (inline asm (x86_64) unsupported): using LLVM for that crate and continuing the build",
                "forge: warning: the proc-macro `mac`, compiled by the Forge backend, could not be loaded by rustc (can't find crate for `mac`, compiling `app`): using LLVM for it and for the host libraries it links, and continuing the build",
                "forge: warning: falling back to LLVM for `legacy_crate` (called `Option::unwrap()`)",
            ]
        )
        fb = bench.parse_forge_fallbacks(stderr)
        self.assertFalse(fb["whole_build_fallback"])
        self.assertEqual(fb["count"], 4)
        by_crate = {c["crate"]: c["reason"] for c in fb["crates"]}
        self.assertEqual(by_crate["unwrap_crate"], "called `Option::unwrap()` on a `None` value")
        self.assertEqual(by_crate["asm_crate"], "inline asm (x86_64) unsupported")
        self.assertIn("can't find crate for `mac`", by_crate["mac"])
        self.assertEqual(by_crate["legacy_crate"], "called `Option::unwrap()`")

    def test_whole_build_fallback_treated_as_failure_in_top500_and_cargo_suite(self) -> None:
        rows = [
            {
                "rank": 1,
                "name": "serde",
                "version": "1.0.200",
                "status": "tested",
                "cargo": {"passed": True, "wall_s": 2.0},
                "baseline": {"passed": True, "whole_build_fallback": False, "wall_s": 1.0, "fallbacks": 0},
                "head": {"passed": False, "whole_build_fallback": True, "wall_s": 2.1, "fallbacks": 1, "error": "whole-build LLVM fallback"},
            },
            {
                "rank": 2,
                "name": "syn",
                "version": "2.0.0",
                "status": "tested",
                "cargo": {"passed": True, "wall_s": 3.0},
                "baseline": {"passed": True, "whole_build_fallback": False, "wall_s": 1.5, "fallbacks": 0},
                # Even if a legacy/synthetic row marked passed=True alongside whole_build_fallback=True, aggregate must treat it as failed.
                "head": {"passed": True, "whole_build_fallback": True, "wall_s": 3.1, "fallbacks": 1, "error": "whole-build LLVM fallback"},
            },
        ]
        summary = bench.aggregate_top500_results(rows)
        self.assertEqual(summary["baseline"]["passed"], 2)
        self.assertEqual(summary["head"]["passed"], 0)
        self.assertEqual(summary["head"]["failed"], 2)
        self.assertEqual(len(summary["regressed"]), 2)

        # Also verify run_top500_suite sets passed=False on whole-build fallback even when exit code is 0.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "top.json"
            cache.write_text(json.dumps([{"rank": 1, "name": "demo", "version": "0.1.0"}]), encoding="utf-8")
            fake_plugin = root / bench.plugin_filename()
            fake_plugin.write_bytes(b"so")
            bundle = {"forge_bin": root / "forge", "plugins": {"nightly-2026-11-13": fake_plugin}}

            def fake_run_timed(cmd, **_kwargs):
                if "forge" in Path(cmd[0]).name:
                    return {
                        "returncode": 0,
                        "timed_out": False,
                        "wall_s": 0.5,
                        "cpu_s": 0.5,
                        "stdout": "",
                        "stderr": "forge: warning: plugin ABI mismatch: compiling everything with LLVM (`forge doctor` says what is wrong)\n",
                    }
                return {"returncode": 0, "timed_out": False, "wall_s": 0.5, "cpu_s": 0.5, "stdout": "", "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_run_timed):
                res = bench.run_top500_suite(
                    root / "work",
                    "nightly-2026-11-13",
                    bundle,
                    bundle,
                    top_n=1,
                    cache_path=cache,
                )
            self.assertEqual(len(res["crates"]), 1)
            self.assertFalse(res["crates"][0]["baseline"]["passed"])
            self.assertTrue(res["crates"][0]["baseline"]["whole_build_fallback"])
            self.assertFalse(res["crates"][0]["head"]["passed"])
            self.assertTrue(res["crates"][0]["head"]["whole_build_fallback"])

    def test_extract_error_snippet_prioritizes_errors_uses_semicolons_and_truncates(self) -> None:
        raw = "\x1b[31merror[E0425]\x1b[0m: cannot find value `x` in this scope\n" + ("noise line\n" * 50) + "error: could not compile `demo`\n"
        snippet = bench.extract_error_snippet(raw, max_chars=120)
        self.assertIn("error[E0425]", snippet)
        self.assertIn("could not compile `demo`", snippet)
        self.assertIn("; ", snippet)
        self.assertNotIn(" | ", snippet)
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
            rust_apps_json = {
                "schema_version": 1,
                "generated_at": "2026-12-06T10:05:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "ripgrep": {
                        "status": "ok",
                        "toolchain": "1.100.1",
                        "identical_stdout": True,
                        "cargo": {"status": "ok", "cold_wall_s": 18.0, "warm_wall_s": 1.2, "noop_wall_s": 0.12, "binary_size_bytes": 6_000_000, "stripped_size_bytes": 4_200_000, "runtime_median_s": 0.030, "output_matches_cargo": True, "fallbacks": 0},
                        "baseline": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 0.7, "noop_wall_s": 0.05, "binary_size_bytes": 5_600_000, "stripped_size_bytes": 4_000_000, "runtime_median_s": 0.029, "output_matches_cargo": True, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 9.5, "warm_wall_s": 0.65, "noop_wall_s": 0.04, "binary_size_bytes": 5_500_000, "stripped_size_bytes": 3_950_000, "runtime_median_s": 0.028, "output_matches_cargo": True, "fallbacks": 0},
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
                ("rust-apps.json", rust_apps_json),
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
            self.assertIn("### `ripgrep`", md)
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

    def test_validate_suite_list(self) -> None:
        self.assertEqual(bench.validate_suite_list("all"), list(bench.ALL_SUITES))
        self.assertEqual(bench.validate_suite_list("core"), list(bench.FAST_SUITES))
        self.assertIn("kernels", bench.FAST_SUITES)
        self.assertEqual(bench.validate_suite_list("external"), ["laravel", "freya"])
        self.assertEqual(bench.validate_suite_list("rust-apps"), ["ripgrep", "typst"])
        self.assertEqual(bench.validate_suite_list("programs,kernels,ripgrep,typst,top500"), ["programs", "kernels", "ripgrep", "typst", "top500"])
        self.assertNotIn("bun", bench.ALL_SUITES)
        with self.assertRaises(ValueError):
            bench.validate_suite_list("bun")
        with self.assertRaises(ValueError):
            bench.validate_suite_list("programs,nonexistent")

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
            # Exact toolchain matching only - prefix must NOT match!
            self.assertIsNone(bench.resolve_plugin_for_tc(bundle, "nightly"))
            self.assertIsNone(bench.resolve_plugin_for_tc(bundle, "nightly-2026-11"))
            self.assertIsNone(bench.resolve_plugin_for_tc(bundle, "nightly-2026-11-13-extra"))


class SecurityValidationAndRobustnessTests(unittest.TestCase):
    def test_max_regression_and_top_crates_validation(self) -> None:
        self.assertEqual(bench.validate_max_regression_pct(0), 0.0)
        self.assertEqual(bench.validate_max_regression_pct(5.5), 5.5)
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1, -10.0, True, False):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                bench.validate_max_regression_pct(bad)

        self.assertEqual(bench.validate_top_crates(1), 1)
        self.assertEqual(bench.validate_top_crates(500), 500)
        self.assertEqual(bench.validate_top_crates(1000), 1000)
        for bad_n in (0, -1, 1001, 5000, True):
            with self.assertRaises(ValueError, msg=f"should reject {bad_n!r}"):
                bench.validate_top_crates(bad_n)

    def test_markdown_escaping_and_size_cap(self) -> None:
        evil = "crate|pipe[link](x)![img](y)<script>`code`\nnewline"
        escaped = bench.escape_md_cell(evil)
        self.assertNotIn("\n", escaped)
        self.assertNotIn("\r", escaped)
        for raw_seq in ("\\|", "\\[", "\\]", "\\<", "\\>", "\\`", "\\!"):
            self.assertIn(raw_seq, escaped)

        # Render a report containing malicious untrusted strings and verify escaping + size cap.
        crates = [
            {
                "rank": i + 1,
                "name": f"evil|crate[{i}]<img!>`x`" if i == 0 else f"crate_{i}",
                "version": "1.0.0",
                "status": "tested",
                "cargo": {"passed": True, "wall_s": 1.0},
                "baseline": {"passed": True, "wall_s": 1.0, "fallbacks": 0},
                "head": {
                    "passed": False,
                    "wall_s": 1.0,
                    "fallbacks": 0,
                    "error": f"err | [bad](https://x) <tag> ![pic](y) `bt`\nline2 {'A' * 180}",
                },
            }
            for i in range(60)
        ]
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-06T12:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": {
                "baseline": {"label": "v0.1.3", "sha": "aaaaaaaaaa"},
                "head": {"label": "HEAD", "sha": "bbbbbbbbbb"},
            },
            "config": {"max_regression_pct": 5.0},
            "suites": {"top500": {"status": "ok", "crates": crates, "summary": bench.aggregate_top500_results(crates)}},
        }
        md_full = bench.render_markdown(report)
        self.assertIn("\\|", md_full)
        self.assertNotIn("<tag>", md_full)
        self.assertIn("\\<tag\\>", md_full)
        self.assertNotIn("![pic]", md_full)

        # Enforce small cap to test clean line-boundary truncation.
        md_capped = bench.render_markdown(report, max_bytes=2048)
        self.assertLessEqual(len(md_capped.encode("utf-8")), 2048)
        self.assertIn("Report truncated", md_capped)

    def test_run_timed_kills_entire_process_group_on_timeout(self) -> None:
        # Start a subshell that spawns a background `sleep 30` grandchild and prints its PID.
        res = bench.run_timed(["sh", "-c", "sleep 30 & echo $!; wait"], timeout=1)
        self.assertTrue(res["timed_out"])
        self.assertEqual(res["returncode"], 124)
        self.assertIn("[timeout after 1s]", res["stderr"])
        pid_lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip().isdigit()]
        self.assertTrue(pid_lines, f"expected grandchild PID in stdout, got: {res['stdout']!r}")
        grandchild_pid = int(pid_lines[0])
        # Give OS a tiny moment to reap if needed, then verify grandchild is dead.
        alive = True
        for _ in range(10):
            try:
                os.kill(grandchild_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        self.assertFalse(alive, f"grandchild process {grandchild_pid} survived timeout!")

    def test_top500_untimed_prefetch_alternating_order_and_time_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crates_list = [{"rank": i + 1, "name": f"crate{i}", "version": "1.0.0"} for i in range(4)]
            cache = root / "top.json"
            cache.write_text(json.dumps(crates_list), encoding="utf-8")
            resume_jsonl = root / "resume.jsonl"
            p_base = root / "base.so"
            p_head = root / "head.so"
            p_base.write_bytes(b"b")
            p_head.write_bytes(b"h")
            base_bundle = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": p_base}}
            head_bundle = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": p_head}}

            calls_by_crate: dict[str, list[str]] = {}

            def fake_run_timed(cmd, cwd=None, **_kwargs):
                cname = Path(cwd).name if cwd else "none"
                exe = Path(cmd[0]).name
                sub = cmd[2] if len(cmd) > 2 else ""
                calls_by_crate.setdefault(cname, []).append(f"{exe}:{sub}")
                return {"returncode": 0, "timed_out": False, "wall_s": 0.2, "cpu_s": 0.2, "stdout": "", "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_run_timed):
                res = bench.run_top500_suite(
                    root / "work",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    top_n=4,
                    cache_path=cache,
                    resume_path=resume_jsonl,
                )

            self.assertEqual(len(res["crates"]), 4)
            self.assertFalse(res["budget_exhausted"])
            # Every crate must run generate-lockfile + fetch BEFORE cargo build, and alternate baseline/head!
            self.assertEqual(
                calls_by_crate["crate0-1.0.0"],
                ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-base:build", "forge-head:build"],
            )
            self.assertEqual(
                calls_by_crate["crate1-1.0.0"],
                ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-head:build", "forge-base:build"],
            )
            self.assertEqual(
                calls_by_crate["crate2-1.0.0"],
                ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-base:build", "forge-head:build"],
            )
            self.assertEqual(
                calls_by_crate["crate3-1.0.0"],
                ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-head:build", "forge-base:build"],
            )
            # Resume JSONL should have 4 lines.
            self.assertEqual(len(resume_jsonl.read_text(encoding="utf-8").splitlines()), 4)

            # Test time budget stops early cleanly.
            monotonic_vals = iter([0.0, 0.5, 100.0])
            with (
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
                patch.object(bench.time, "monotonic", side_effect=lambda: next(monotonic_vals, 200.0)),
            ):
                partial = bench.run_top500_suite(
                    root / "work2",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    top_n=4,
                    cache_path=cache,
                    time_budget_s=10,
                )
            self.assertTrue(partial["budget_exhausted"])
            self.assertEqual(partial["completed_crates"], 1)
            self.assertEqual(partial["planned_crates"], 4)

            # Headroom guard: stops after >=1 crate when remaining budget < 5 * crate_timeout.
            headroom_vals = iter([0.0, 0.5, 45.0])
            with (
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
                patch.object(bench.time, "monotonic", side_effect=lambda: next(headroom_vals, 50.0)),
            ):
                headroom_partial = bench.run_top500_suite(
                    root / "work3",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    top_n=4,
                    cache_path=cache,
                    crate_timeout=20,
                    time_budget_s=100,
                )
            self.assertTrue(headroom_partial["budget_exhausted"])
            self.assertEqual(headroom_partial["completed_crates"], 1)

    def test_bundle_no_checkout_detached_restore_when_bench_head_equals_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q", "-b", "main", str(src)], check=True, env=env)
            (src / "a.txt").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(src), "add", "a.txt"], check=True, env=env)
            subprocess.run(["git", "-C", str(src), "commit", "-q", "-m", "c1"], check=True, env=env)
            sha1 = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

            (src / "a.txt").write_text("v2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(src), "add", "a.txt"], check=True, env=env)
            subprocess.run(["git", "-C", str(src), "commit", "-q", "-m", "c2"], check=True, env=env)
            sha2 = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

            # Simulate default dispatch where bench-head == HEAD.
            subprocess.run(["git", "-C", str(src), "branch", "-f", "bench-baseline", sha1], check=True)
            subprocess.run(["git", "-C", str(src), "branch", "-f", "bench-head", sha2], check=True)
            bundle = root / "forge-src.bundle"
            subprocess.run(["git", "-C", str(src), "bundle", "create", "-q", str(bundle), "HEAD", "bench-baseline", "bench-head"], check=True)

            # Restore with --no-checkout + --detach (exact sequence used in benchmark.yml).
            dst = root / "forge-repo"
            subprocess.run(["git", "clone", "-q", "--no-checkout", str(bundle), str(dst)], check=True)
            subprocess.run(["git", "-C", str(dst), "checkout", "-q", "--detach", "origin/bench-head"], check=True)
            subprocess.run(["git", "-C", str(dst), "branch", "-f", "bench-baseline", "origin/bench-baseline"], check=True)
            subprocess.run(["git", "-C", str(dst), "branch", "-f", "bench-head", "origin/bench-head"], check=True)

            self.assertEqual(bench.resolve_git_sha(dst, "bench-baseline"), sha1)
            self.assertEqual(bench.resolve_git_sha(dst, "bench-head"), sha2)
            # Also test origin/<ref> auto-fallback when local ref doesn't exist.
            subprocess.run(["git", "-C", str(dst), "branch", "-D", "bench-baseline"], check=True, capture_output=True)
            self.assertEqual(bench.resolve_git_sha(dst, "bench-baseline"), sha1)

    def test_prepare_synbench_input_uses_staged_input_when_crates_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            syn_dir = root / "bench" / "compile" / "synbench"
            (syn_dir / "src").mkdir(parents=True)
            (syn_dir / "src" / "main.rs").write_text("fn tiny() {}\n", encoding="utf-8")
            (syn_dir / "synbench-input.rs").write_text("fn staged_big_input() {}\n", encoding="utf-8")
            work = root / "work"
            work.mkdir()
            out = bench.prepare_synbench_input(root, work)
            self.assertEqual(out.read_text(encoding="utf-8"), "fn staged_big_input() {}\n")

    def test_suite_exception_does_not_abort_remaining_suites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "forge"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bundle = {
                "dir": root,
                "manifest": {"ref": "v0.1.3", "label": "v0.1.3", "git_sha": "abc1234567", "toolchains": ["nightly-2026-11-13"]},
                "forge_bin": fake_bin,
                "plugins": {"nightly-2026-11-13": root / "plugin.so"},
            }
            out_json = root / "out.json"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=fake_bundle),
                patch.object(bench, "run_programs_suite", side_effect=RuntimeError("unexpected crash")),
                patch.object(
                    bench,
                    "run_cargo_project_suite",
                    return_value={
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "cargo": {"status": "ok", "cold_wall_s": 2.0},
                        "baseline": {"status": "ok", "cold_wall_s": 1.0, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 1.0, "fallbacks": 0},
                    },
                ),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = bench.main(
                    [
                        "--only",
                        "programs,realworld",
                        "--baseline-bin-dir",
                        str(root),
                        "--head-bin-dir",
                        str(root),
                        "--json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["suites"]["programs"]["status"], "error")
            self.assertIn("unexpected crash", data["suites"]["programs"]["error"])
            self.assertEqual(data["suites"]["realworld"]["status"], "ok")
            self.assertTrue(any(r["suite"] == "programs" for r in data["regressions"]))


class SymlinkCopyAndFixturesTests(unittest.TestCase):
    def test_copy_project_tree_preserves_dangling_and_valid_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "bun-origin"
            fixture_dir = src / "test" / "cli" / "install" / "registry" / "fixtures" / "old_pnpm_node_modules"
            fixture_dir.mkdir(parents=True)
            (src / "src").mkdir()
            (src / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            (src / "target").mkdir()
            (src / "target" / "ignored.txt").write_text("skip\n", encoding="utf-8")
            (src / "build").mkdir()
            (src / "build" / "ignored.txt").write_text("skip\n", encoding="utf-8")
            (src / "scripts" / "build" / "rust").mkdir(parents=True)
            (src / "scripts" / "build" / "rust" / "units.ts").write_text("// keep nested build dir\n", encoding="utf-8")
            (src / ".git").mkdir()
            (src / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

            dangling = fixture_dir / "basic-1"
            os.symlink("../../nonexistent-target/basic-1", dangling)
            valid_link = src / "src" / "alias.rs"
            os.symlink("main.rs", valid_link)

            dst = root / "bun-cargo"
            bench.copy_project_tree(src, dst, ignore_names=(".git",), ignore_root_only=("build", "target"))

            copied_dangling = dst / "test" / "cli" / "install" / "registry" / "fixtures" / "old_pnpm_node_modules" / "basic-1"
            self.assertTrue(copied_dangling.is_symlink())
            self.assertFalse(copied_dangling.exists())
            self.assertEqual(os.readlink(copied_dangling), "../../nonexistent-target/basic-1")

            copied_valid = dst / "src" / "alias.rs"
            self.assertTrue(copied_valid.is_symlink())
            self.assertEqual(os.readlink(copied_valid), "main.rs")
            self.assertEqual(copied_valid.read_text(encoding="utf-8"), "fn main() {}\n")

            self.assertFalse((dst / "target").exists())
            self.assertFalse((dst / "build").exists())
            self.assertFalse((dst / ".git").exists())
            self.assertTrue((dst / "scripts" / "build" / "rust" / "units.ts").is_file())

            freed = bench.cleanup_directory(dst)
            self.assertGreater(freed, 0)
            self.assertFalse(dst.exists())

    def test_find_leaf_rs_file_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            (proj / "src").mkdir(parents=True)
            os.symlink("does-not-exist.rs", proj / "src" / "a_dangling.rs")
            real = proj / "src" / "z_real.rs"
            real.write_text("pub fn ok() {}\n", encoding="utf-8")
            os.symlink("z_real.rs", proj / "src" / "b_symlink.rs")
            self.assertEqual(bench.find_leaf_rs_file(proj), real)

    def test_cargo_suite_rebuild_failures_set_failed_status_and_flag_regressions(self) -> None:
        for mode in ("warm", "noop", "both"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "proj"
                (src / "src").mkdir(parents=True)
                (src / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
                (src / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

                fake_plugin = root / bench.plugin_filename()
                fake_plugin.write_bytes(b"so")
                bundle = {"forge_bin": root / "forge", "plugins": {"nightly-2026-11-13": fake_plugin}}
                calls_by_proj: dict[str, int] = {}

                def fake_run_timed(cmd, **kwargs):
                    cwd = Path(kwargs["cwd"]).name
                    idx = calls_by_proj.get(cwd, 0)
                    calls_by_proj[cwd] = idx + 1
                    if cwd == "proj-head":
                        if idx == 1 and mode in ("warm", "both"):
                            return {"returncode": 1, "timed_out": False, "wall_s": 0.1, "cpu_s": 0.1, "stdout": "", "stderr": "error: warm boom"}
                        if idx == 2 and mode in ("noop", "both"):
                            return {"returncode": 1, "timed_out": False, "wall_s": 0.1, "cpu_s": 0.1, "stdout": "", "stderr": "error: noop boom"}
                    return {"returncode": 0, "timed_out": False, "wall_s": 0.2, "cpu_s": 0.2, "stdout": "", "stderr": ""}

                with (
                    patch.object(bench, "ensure_toolchain_installed", return_value=True),
                    patch.object(bench.subprocess, "run"),
                    patch.object(bench, "find_release_binary", return_value=None),
                    patch.object(bench, "run_timed", side_effect=fake_run_timed),
                ):
                    res = bench.run_cargo_project_suite(
                        "realworld",
                        src,
                        root / "work",
                        "nightly-2026-11-13",
                        bundle,
                        bundle,
                        run_binary=False,
                    )

                self.assertEqual(res["status"], "failed")
                self.assertEqual(res["baseline"]["status"], "ok")
                self.assertEqual(res["head"]["status"], "failed")
                expected_err = "noop boom" if mode == "noop" else "warm boom"
                self.assertIn(expected_err, res["head"]["error"] or "")

                regs = bench.analyze_regressions(
                    {"host": {"target": "x86_64-unknown-linux-gnu"}, "suites": {"realworld": res}},
                    5.0,
                )
                self.assertTrue(
                    any(r["suite"] == "realworld" and r["severity"] == "failure" and r["metric"] == "build" for r in regs),
                    f"expected build failure regression for {mode}, got {regs}",
                )

    def test_all_copytree_calls_in_bench_py_use_symlinks_true(self) -> None:
        import ast

        tree = ast.parse(BENCH_PATH.read_text(encoding="utf-8"))
        copytree_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "copytree"
        ]
        self.assertGreaterEqual(len(copytree_calls), 1)
        for call in copytree_calls:
            kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
            self.assertIn("symlinks", kw, msg=f"copytree at line {call.lineno} missing symlinks=True")
            self.assertIsInstance(kw["symlinks"], ast.Constant)
            self.assertIs(kw["symlinks"].value, True)


class FailedBuildRegressionBunGitAndFreyaSubmoduleTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.1.3", "ref": "v0.1.3", "sha": "3b644fe08c111111", "tag": "v0.1.3"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "2b6a9159de222222", "tag": None},
        }

    def test_analyze_regressions_never_compares_metrics_on_failed_builds(self) -> None:
        # Exact run 47645518247 freya scenario: cargo + baseline + head all failed,
        # and head took 35.07% longer before failing than baseline did.
        freya_all_failed = {
            "generated_at": "2026-12-06T12:06:46Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0},
            "suites": {
                "freya": {
                    "status": "failed",
                    "toolchain": "1.100.1",
                    "cargo": {
                        "status": "failed",
                        "cold_wall_s": 120.2667,
                        "warm_wall_s": None,
                        "noop_wall_s": None,
                        "binary_size_bytes": None,
                        "stripped_size_bytes": None,
                        "fallbacks": 0,
                        "error": "panicked at crates/freya-icons/build.rs:17:9",
                    },
                    "baseline": {
                        "status": "failed",
                        "cold_wall_s": 72.0542,
                        "warm_wall_s": 1.0,
                        "noop_wall_s": 0.1,
                        "binary_size_bytes": 1000,
                        "stripped_size_bytes": 800,
                        "runtime_median_s": 0.5,
                        "fallbacks": 0,
                        "error": "assembler failed on pulp",
                    },
                    "head": {
                        "status": "failed",
                        "cold_wall_s": 97.3243,
                        "warm_wall_s": 2.0,
                        "noop_wall_s": 0.5,
                        "binary_size_bytes": 2000,
                        "stripped_size_bytes": 1600,
                        "runtime_median_s": 1.0,
                        "fallbacks": 2,
                        "error": "panicked at crates/freya-icons/build.rs:17:9",
                    },
                },
                "ripgrep": {
                    "status": "failed",
                    "toolchain": "1.100.1",
                    "cargo": {"status": "failed", "cold_wall_s": 54.6, "error": "upstream registry error"},
                    "baseline": {"status": "failed", "cold_wall_s": 40.0, "binary_size_bytes": 100, "fallbacks": 0, "error": "upstream"},
                    "head": {"status": "failed", "cold_wall_s": 60.0, "binary_size_bytes": 200, "fallbacks": 1, "error": "upstream"},
                },
                "programs": {
                    "status": "compile_failed",
                    "programs": [
                        {
                            "name": "broken_prog",
                            "status": "compile_failed",
                            "cargo": {"compiled": False, "compile_wall_s": 0.5, "error": "upstream syntax error"},
                            "baseline": {"compiled": False, "compile_wall_s": 0.2, "binary_size_bytes": 100, "runtime_median_s": 0.1},
                            "head": {"compiled": False, "compile_wall_s": 0.8, "binary_size_bytes": 500, "runtime_median_s": 0.9},
                        }
                    ],
                },
            },
        }

        regs = bench.analyze_regressions(freya_all_failed, 5.0)
        # Must NOT emit any timing/size/fallback regression or Forge failure.
        self.assertEqual([r for r in regs if r["severity"] in ("regression", "failure")], [])
        self.assertFalse(bench._has_blocking_regressions(regs))
        # Must distinctly flag cargo + head external failures.
        self.assertEqual({r["suite"] for r in regs}, {"freya", "ripgrep", "programs"})
        self.assertTrue(all(r["severity"] == "external_failure" for r in regs))
        self.assertTrue(all(r["delta_pct"] is None for r in regs))

        md = bench.render_markdown(freya_all_failed)
        self.assertNotIn("+35.1%", md)
        self.assertNotIn("1.24x", md)
        self.assertIn("External / Environment Failures", md)
        self.assertIn("| Status | **failed** | **failed** | **failed** | - | - |", md)
        self.assertIn("failed (97.32 s)", md)
        self.assertIn("freya-icons/build.rs:17:9", md)
        self.assertNotIn(":warning:", md)

    def test_analyze_regressions_flags_failure_when_cargo_or_baseline_succeeded(self) -> None:
        # Case 1: cargo ok, baseline failed, head failed (slower wall_s) -> failure, NO timing regression.
        report_cargo_ok = {
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "suites": {
                "freya": {
                    "status": "failed",
                    "cargo": {"status": "ok", "cold_wall_s": 120.0},
                    "baseline": {"status": "failed", "cold_wall_s": 50.0, "error": "pulp asm"},
                    "head": {"status": "failed", "cold_wall_s": 95.0, "error": "ice"},
                },
                "typst": {
                    "status": "failed",
                    "cargo": {"status": "ok", "cold_wall_s": 100.0},
                    "baseline": {"status": "failed", "cold_wall_s": 40.0, "error": "ice"},
                    "head": {"status": "failed", "cold_wall_s": 80.0, "error": "ice"},
                },
            },
        }
        regs = bench.analyze_regressions(report_cargo_ok, 5.0)
        self.assertEqual(len(regs), 2)
        self.assertTrue(all(r["severity"] == "failure" for r in regs))
        self.assertTrue(all(r["metric"] == "build" for r in regs))
        self.assertTrue(bench._has_blocking_regressions(regs))

        # Case 2: cargo ok, baseline ok, head failed (even with slower wall_s) -> single failure, NO timing regression.
        report_base_ok = {
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "suites": {
                "freya": {
                    "status": "failed",
                    "cargo": {"status": "ok", "cold_wall_s": 120.0},
                    "baseline": {"status": "ok", "cold_wall_s": 60.0, "binary_size_bytes": 1000, "fallbacks": 0},
                    "head": {"status": "failed", "cold_wall_s": 120.0, "binary_size_bytes": 5000, "fallbacks": 3, "error": "boom"},
                }
            },
        }
        regs_base = bench.analyze_regressions(report_base_ok, 5.0)
        self.assertEqual(len(regs_base), 1)
        self.assertEqual(regs_base[0]["severity"], "failure")
        self.assertEqual(regs_base[0]["metric"], "build")
        self.assertEqual(regs_base[0]["baseline"], "ok")

        # Case 3: cargo ok, baseline failed, head succeeded -> newly fixed build, NO regressions!
        report_fixed = {
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "suites": {
                "freya": {
                    "status": "failed",
                    "cargo": {"status": "ok", "cold_wall_s": 120.0},
                    "baseline": {"status": "failed", "cold_wall_s": 50.0, "fallbacks": 0, "error": "pulp"},
                    "head": {"status": "ok", "cold_wall_s": 90.0, "fallbacks": 1},
                }
            },
        }
        self.assertEqual(bench.analyze_regressions(report_fixed, 5.0), [])

    def test_freya_clone_recurses_submodules_and_preserves_icons_on_copy(self) -> None:
        seen_cmds: list[list[str]] = []

        pinned_sha = "0123456789abcdef0123456789abcdef01234567"

        def fake_run_timed(cmd, **_kwargs):
            seen_cmds.append(list(cmd))
            stdout = f"{pinned_sha}\n" if list(cmd) == ["git", "rev-parse", "HEAD"] else ""
            return {"returncode": 0, "timed_out": False, "wall_s": 0.01, "cpu_s": 0.01, "stdout": stdout, "stderr": ""}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(bench, "run_timed", side_effect=fake_run_timed):
                dst1, err1 = bench.clone_or_use_repo(
                    bench.FREYA_REPO_URL, None, root / "freya-head", recurse_submodules=True
                )
                self.assertIsNone(err1)
                self.assertEqual(dst1, root / "freya-head")
                self.assertEqual(
                    seen_cmds[-1],
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "--recurse-submodules",
                        "--shallow-submodules",
                        bench.FREYA_REPO_URL,
                        str(root / "freya-head"),
                    ],
                )

                seen_cmds.clear()
                dst2, err2 = bench.clone_or_use_repo(
                    bench.FREYA_REPO_URL,
                    None,
                    root / "freya-ref",
                    ref=pinned_sha,
                    recurse_submodules=True,
                )
                self.assertIsNone(err2)
                self.assertEqual(dst2, root / "freya-ref")
                self.assertIn(["git", "rev-parse", "HEAD"], seen_cmds)
                self.assertIn(
                    ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
                    seen_cmds,
                )
                self.assertLess(
                    seen_cmds.index(["git", "rev-parse", "HEAD"]),
                    seen_cmds.index(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"]),
                )

            # Verify copy_project_tree preserves submodule SVG assets (for freya-icons/build.rs) while omitting `.git`.
            freya_src = root / "freya-src"
            icons_dir = freya_src / "crates" / "freya-icons" / "external" / "lucide" / "icons"
            icons_dir.mkdir(parents=True)
            (freya_src / ".git").mkdir()
            (freya_src / "crates" / "freya-icons" / "external" / "lucide" / ".git").write_text(
                "gitdir: ../../../../.git/modules/crates/freya-icons/external/lucide\n", encoding="utf-8"
            )
            (icons_dir / "check.svg").write_text("<svg/>\n", encoding="utf-8")

            freya_copy = root / "freya-copy"
            bench.copy_project_tree(freya_src, freya_copy, ignore_names=(".git",), ignore_root_only=("target",))
            self.assertTrue((freya_copy / "crates/freya-icons/external/lucide/icons/check.svg").is_file())
            self.assertFalse((freya_copy / ".git").exists())
            self.assertFalse((freya_copy / "crates/freya-icons/external/lucide/.git").exists())

            # Verify `main --only freya` passes recurse_submodules=True to clone_or_use_repo.
            fake_bin = root / "forge"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bundle = {
                "dir": root,
                "manifest": {"ref": "v0.1.3", "label": "v0.1.3", "git_sha": "abc1234567", "toolchains": ["1.100.1"]},
                "forge_bin": fake_bin,
                "plugins": {"1.100.1": root / "plugin.so"},
            }
            clone_kwargs: list[dict] = []

            def spy_clone(repo_url, local_dir, dest_dir, **kwargs):
                clone_kwargs.append({"repo_url": repo_url, **kwargs})
                return freya_src, None

            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=fake_bundle),
                patch.object(bench, "clone_or_use_repo", side_effect=spy_clone),
                patch.object(
                    bench,
                    "run_cargo_project_suite",
                    return_value={
                        "status": "ok",
                        "toolchain": "1.100.1",
                        "cargo": {"status": "ok", "cold_wall_s": 10.0},
                        "baseline": {"status": "ok", "cold_wall_s": 8.0, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 7.5, "fallbacks": 0},
                    },
                ),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = bench.main(
                    [
                        "--only",
                        "freya",
                        "--baseline-bin-dir",
                        str(root),
                        "--head-bin-dir",
                        str(root),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(clone_kwargs), 1)
            self.assertEqual(clone_kwargs[0]["repo_url"], bench.FREYA_REPO_URL)
            self.assertEqual(clone_kwargs[0].get("ref"), bench.DEFAULT_FREYA_REF)
            self.assertTrue(clone_kwargs[0].get("recurse_submodules"))


class ShopifySuiteTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.1.4", "ref": "v0.1.4", "sha": "03e8413aaa111111", "tag": "v0.1.4"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "52a628dbbb222222", "tag": None},
        }

    def test_shopify_cart_matches_standalone_runner_and_profile_validation(self) -> None:
        run_py = BENCH_PATH.parent.parent / "benchmarks" / "shopify-function" / "run.py"
        spec = importlib.util.spec_from_file_location("shopify_standalone_run", run_py)
        assert spec and spec.loader
        smod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smod)

        for n in (3, 50, 200):
            self.assertEqual(bench.make_shopify_cart(n), smod.make_cart(n))

        self.assertIn("shopify", bench.ALL_SUITES)
        self.assertEqual(bench.validate_suite_list("shopify"), ["shopify"])
        self.assertEqual(bench.validate_shopify_profiles(""), list(bench.DEFAULT_SHOPIFY_PROFILES))
        self.assertEqual(bench.validate_shopify_profiles("O3,Oz+LTO,Oz+LTO+std,O3"), ["O3", "Oz+LTO", "Oz+LTO+std"])
        with self.assertRaises(ValueError):
            bench.validate_shopify_profiles("Oz+LTO,bogus")

    def test_measure_wasm_code_stats_parses_wasm_tools_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wasm = Path(tmp) / "fn.wasm"
            wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")

            with patch.object(bench.shutil, "which", return_value=None):
                self.assertIsNone(bench.measure_wasm_code_stats(wasm))

            objdump_out = "code     | 0x0000100 - 0x0001100 | 4096 bytes | 20 count\n"
            print_out = "\n".join(
                [
                    "(module",
                    "  (func (;0;) (type 0)",
                    "    (local i32 i64 f32 v128)",
                    "    local.get 0",
                    "    i32.const 1",
                    "    i32.add",
                    "  )",
                    "  (data (;0;) \"hello\")",
                    ")",
                ]
            )

            def fake_subproc(cmd, **_kwargs):
                sub = cmd[1]
                return subprocess.CompletedProcess(cmd, 0, stdout=objdump_out if sub == "objdump" else print_out, stderr="")

            with (
                patch.object(bench.shutil, "which", return_value="/usr/local/bin/wasm-tools"),
                patch.object(bench.subprocess, "run", side_effect=fake_subproc),
            ):
                stats = bench.measure_wasm_code_stats(wasm)
            self.assertEqual(stats, {"code_bytes": 4096, "static_instrs": 3, "locals": 4})

    def test_shopify_wasm_runner_modes_and_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wasm = Path(tmp) / "fn.wasm"
            wasm.write_bytes(b"\x00asm")

            # 1. function-runner preferred when on PATH
            def which_fr(name, path=None):
                return "/usr/bin/function-runner" if name == "function-runner" else None

            fr_stdout = json.dumps({"output": {"discounts": [], "discountApplicationStrategy": "ALL"}, "instructions": 123456})
            with (
                patch.object(bench.shutil, "which", side_effect=which_fr),
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["function-runner"], 0, stdout=fr_stdout, stderr=""),
                ),
            ):
                runner = bench.ShopifyWasmRunner()
                self.assertTrue(runner.available)
                self.assertEqual(runner.name, "function-runner")
                out_bytes, instrs = runner.run(wasm, "{}")
                self.assertEqual(out_bytes, b'{"discountApplicationStrategy":"ALL","discounts":[]}')
                self.assertEqual(instrs, 123456)

            # 2. wasmtime CLI output-only fallback when function-runner and python wasmtime are absent
            def which_wt(name, path=None):
                return "/usr/bin/wasmtime" if name == "wasmtime" else None

            orig_import = __import__

            def fake_import(name, *args, **kwargs):
                if name == "wasmtime":
                    raise ImportError("no python wasmtime")
                return orig_import(name, *args, **kwargs)

            with (
                patch.object(bench.shutil, "which", side_effect=which_wt),
                patch("builtins.__import__", side_effect=fake_import),
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["wasmtime"], 0, stdout=b'{"discounts":[]}', stderr=b""),
                ),
            ):
                runner_cli = bench.ShopifyWasmRunner()
                self.assertTrue(runner_cli.available)
                self.assertEqual(runner_cli.name, "wasmtime (no fuel)")
                out_b, instr_cli = runner_cli.run(wasm, "{}")
                self.assertEqual(out_b, b'{"discounts":[]}')
                self.assertIsNone(instr_cli)

            # 3. No runner available
            with (
                patch.object(bench.shutil, "which", return_value=None),
                patch("builtins.__import__", side_effect=fake_import),
            ):
                runner_none = bench.ShopifyWasmRunner()
                self.assertFalse(runner_none.available)

    def test_ensure_rust_target_installed_present_readonly_and_add(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sysroot = Path(tmp) / "sysroot"
            rustlib = sysroot / "lib" / "rustlib"
            (rustlib / "wasm32-wasip1").mkdir(parents=True)

            # Case 1: already installed -> succeeds without invoking rustup
            with patch.object(
                bench.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["rustc"], 0, stdout=str(sysroot) + "\n", stderr=""),
            ) as mock_run:
                ok, err = bench.ensure_rust_target_installed("nightly-2026-11-13", "wasm32-wasip1", {"PATH": "/usr/bin"})
            self.assertTrue(ok)
            self.assertIsNone(err)
            self.assertEqual(mock_run.call_count, 1)

            # Case 2: missing target + writable -> calls rustup target add
            (rustlib / "wasm32-wasip1").rmdir()
            calls: list[list[str]] = []

            def fake_subproc(cmd, **_kwargs):
                calls.append(list(cmd))
                if "--print" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout=str(sysroot) + "\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.object(bench.subprocess, "run", side_effect=fake_subproc):
                ok2, err2 = bench.ensure_rust_target_installed("nightly-2026-11-13", "wasm32-wasip1", {"PATH": "/usr/bin"})
            self.assertTrue(ok2)
            self.assertIsNone(err2)
            self.assertEqual(len(calls), 2)
            self.assertIn("target", calls[1])
            self.assertIn("wasm32-wasip1", calls[1])

            # Case 3: missing target + read-only rustlib -> clear error without rustup call
            with (
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["rustc"], 0, stdout=str(sysroot) + "\n", stderr=""),
                ),
                patch.object(bench.os, "access", return_value=False),
            ):
                ok3, err3 = bench.ensure_rust_target_installed("nightly-2026-11-13", "wasm32-wasip1", {"PATH": "/usr/bin"})
            self.assertFalse(ok3)
            self.assertIn("read-only", err3 or "")

    def test_run_shopify_suite_success_mismatch_and_whole_build_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            proj = repo / "benchmarks" / "shopify-function"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text('[package]\nname = "shopify-function-bench"\nversion = "0.1.0"\n', encoding="utf-8")
            orig_main_src = "fn main() {}\n"
            (proj / "src" / "main.rs").write_text(orig_main_src, encoding="utf-8")

            p_base = root / "base.so"
            p_head = root / "head.so"
            p_base.write_bytes(b"base")
            p_head.write_bytes(b"head")
            base_bundle = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": p_base}}
            head_bundle = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": p_head}}

            seen_envs: list[tuple[str, str | None, str | None, str | None]] = []

            def make_fake_run_timed(*, head_whole_fb: bool = False):
                def _fake(cmd, cwd=None, env=None, **_kwargs):
                    exe = Path(cmd[0]).name
                    tdir = Path(env["CARGO_TARGET_DIR"])
                    wasm_out = tdir / bench.SHOPIFY_TARGET / "release" / "shopify-function-bench.wasm"
                    wasm_out.parent.mkdir(parents=True, exist_ok=True)
                    is_incr = "// forge-bench incr touch" in (Path(cwd) / "src" / "main.rs").read_text(encoding="utf-8")
                    if not is_incr:
                        seen_envs.append(
                            (
                                exe,
                                env.get("CARGO_PROFILE_RELEASE_OPT_LEVEL"),
                                env.get("CARGO_PROFILE_RELEASE_LTO"),
                                env.get("FORGE_BUILD_STD"),
                            )
                        )
                    payload = b"\x00asm" + (b"A" * (10000 if exe == "cargo" else 10500 if exe == "forge-base" else 10200))
                    wasm_out.write_bytes(payload)
                    stderr = ""
                    if head_whole_fb and exe == "forge-head" and not is_incr:
                        stderr = "forge: warning: plugin mismatch: compiling everything with LLVM\n"
                    return {
                        "returncode": 0,
                        "timed_out": False,
                        "wall_s": 0.4 if is_incr else 2.0,
                        "cpu_s": 0.3 if is_incr else 1.8,
                        "stdout": "",
                        "stderr": stderr,
                    }

                return _fake

            class FakeRunner:
                def __init__(self, mismatch_head_50: bool = False):
                    self.available = True
                    self.name = "python-wasmtime"
                    self.mismatch_head_50 = mismatch_head_50

                def run(self, wasm_path: Path, payload: str, **_kwargs):
                    n_lines = len(json.loads(payload)["cart"]["lines"])
                    is_head = "head" in str(wasm_path)
                    if self.mismatch_head_50 and is_head and n_lines == 50:
                        return b'{"discounts":[{"message":"WRONG"}]}', 500_000
                    return f'{{"discounts":[],"n":{n_lines}}}'.encode("utf-8"), n_lines * 1000

            # 1. Clean 3-way run across Oz+LTO and Oz+LTO+std
            with (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "ensure_rust_target_installed", return_value=(True, None)),
                patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner()),
                patch.object(
                    bench,
                    "measure_wasm_code_stats",
                    return_value={"code_bytes": 8192, "static_instrs": 1200, "locals": 90},
                ),
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["cargo"], 0, stdout="", stderr=""),
                ),
                patch.object(bench, "run_timed", side_effect=make_fake_run_timed()),
            ):
                res = bench.run_shopify_suite(
                    repo,
                    root / "work-ok",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    profiles=["Oz+LTO", "Oz+LTO+std"],
                )

            # Repo src/main.rs must NEVER be modified!
            self.assertEqual((proj / "src" / "main.rs").read_text(encoding="utf-8"), orig_main_src)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["runner"], "python-wasmtime")
            self.assertEqual(len(res["profiles"]), 2)
            p0 = res["profiles"][0]
            self.assertEqual(p0["profile"], "Oz+LTO")
            self.assertTrue(p0["identical_json"])
            self.assertEqual(p0["head"]["wasm_size_bytes"], 10204)
            self.assertGreater(p0["head"]["gzip_size_bytes"], 0)
            self.assertEqual(p0["head"]["code_bytes"], 8192)
            self.assertEqual(p0["head"]["exec_3"], 3000)
            self.assertEqual(p0["head"]["exec_50"], 50000)
            self.assertEqual(p0["head"]["exec_200"], 200000)
            self.assertEqual(p0["head"]["clean_wall_s"], 2.0)
            self.assertEqual(p0["head"]["incr_wall_s"], 0.4)
            self.assertTrue(p0["head"]["output_matches_cargo"])
            # FORGE_BUILD_STD=1 only on Forge variants for Oz+LTO+std, never on cargo
            self.assertIn(("cargo", "z", "fat", None), seen_envs)
            self.assertIn(("forge-head", "z", "fat", "1"), seen_envs)

            # 2. JSON stdout mismatch fails the profile
            with (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "ensure_rust_target_installed", return_value=(True, None)),
                patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner(mismatch_head_50=True)),
                patch.object(bench, "measure_wasm_code_stats", return_value=None),
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["cargo"], 0, stdout="", stderr=""),
                ),
                patch.object(bench, "run_timed", side_effect=make_fake_run_timed()),
            ):
                res_mm = bench.run_shopify_suite(
                    repo,
                    root / "work-mm",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    profiles=["O3"],
                )
            self.assertEqual(res_mm["status"], "output_mismatch")
            self.assertEqual(res_mm["profiles"][0]["status"], "output_mismatch")
            self.assertFalse(res_mm["profiles"][0]["identical_json"])
            self.assertFalse(res_mm["profiles"][0]["head"]["output_matches_cargo"])
            self.assertEqual(res_mm["profiles"][0]["json_mismatches"][0]["cart_lines"], 50)

            # 3. Whole-build LLVM fallback treated as failure
            with (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "ensure_rust_target_installed", return_value=(True, None)),
                patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner()),
                patch.object(bench, "measure_wasm_code_stats", return_value=None),
                patch.object(
                    bench.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["cargo"], 0, stdout="", stderr=""),
                ),
                patch.object(bench, "run_timed", side_effect=make_fake_run_timed(head_whole_fb=True)),
            ):
                res_fb = bench.run_shopify_suite(
                    repo,
                    root / "work-fb",
                    "nightly-2026-11-13",
                    base_bundle,
                    head_bundle,
                    profiles=["O3"],
                )
            self.assertEqual(res_fb["status"], "failed")
            self.assertEqual(res_fb["profiles"][0]["head"]["status"], "failed")
            self.assertTrue(res_fb["profiles"][0]["head"]["whole_build_fallback"])

    def test_analyze_regressions_shopify_metrics_and_failed_build_gating(self) -> None:
        # 1. Size, exec_200, clean_wall_s, incr_wall_s, fallbacks, and JSON mismatch regressions
        report_reg = {
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "suites": {
                "shopify": {
                    "status": "output_mismatch",
                    "profiles": [
                        {
                            "profile": "Oz+LTO",
                            "status": "output_mismatch",
                            "identical_json": False,
                            "json_mismatches": [{"cart_lines": 200, "variant": "head", "detail": "diff on 200L"}],
                            "cargo": {
                                "status": "ok",
                                "wasm_size_bytes": 100_000,
                                "exec_200": 1_000_000,
                                "clean_wall_s": 5.0,
                                "incr_wall_s": 0.8,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "baseline": {
                                "status": "ok",
                                "wasm_size_bytes": 100_000,
                                "exec_200": 1_000_000,
                                "clean_wall_s": 2.0,
                                "incr_wall_s": 0.5,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "head": {
                                "status": "ok",
                                "wasm_size_bytes": 112_000,  # +12%
                                "exec_200": 1_100_000,  # +10%
                                "clean_wall_s": 2.4,  # +20%
                                "incr_wall_s": 0.6,  # +20%
                                "output_matches_cargo": False,
                                "fallbacks": 1,
                            },
                        }
                    ],
                }
            },
        }
        regs = bench.analyze_regressions(report_reg, 5.0)
        metrics = {r["metric"] for r in regs}
        self.assertEqual(
            metrics,
            {
                "Oz+LTO JSON stdout",
                "Oz+LTO LLVM fallbacks",
                "Oz+LTO wasm size",
                "Oz+LTO exec 200L",
                "Oz+LTO clean build",
                "Oz+LTO incr build",
            },
        )
        self.assertTrue(bench._has_blocking_regressions(regs))

        # 2. Failed-build gating (PR #285 rule): NEVER compare timing/size/exec/fallbacks unless BOTH baseline & head ok
        report_failed = {
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "suites": {
                "shopify": {
                    "status": "failed",
                    "profiles": [
                        {
                            "profile": "O3",
                            "status": "failed",
                            "cargo": {"status": "failed", "clean_wall_s": 4.0, "error": "upstream err"},
                            "baseline": {
                                "status": "failed",
                                "clean_wall_s": 1.0,
                                "wasm_size_bytes": 100_000,
                                "exec_200": 500_000,
                                "fallbacks": 0,
                            },
                            "head": {
                                "status": "failed",
                                "clean_wall_s": 3.0,
                                "wasm_size_bytes": 200_000,
                                "exec_200": 900_000,
                                "fallbacks": 2,
                                "error": "upstream err",
                            },
                        },
                        {
                            "profile": "Oz",
                            "status": "failed",
                            "cargo": {"status": "ok", "clean_wall_s": 4.0},
                            "baseline": {"status": "ok", "clean_wall_s": 2.0, "wasm_size_bytes": 100_000, "exec_200": 500_000},
                            "head": {
                                "status": "failed",
                                "clean_wall_s": 5.0,
                                "wasm_size_bytes": 250_000,
                                "exec_200": 999_000,
                                "error": "wasm trap",
                            },
                        },
                        {
                            "profile": "Os+LTO",
                            "status": "failed",
                            "cargo": {"status": "ok", "clean_wall_s": 4.0},
                            "baseline": {"status": "failed", "clean_wall_s": 1.0, "wasm_size_bytes": 100_000},
                            "head": {
                                "status": "ok",
                                "clean_wall_s": 2.5,
                                "wasm_size_bytes": 150_000,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                        },
                    ],
                }
            },
        }
        regs_f = bench.analyze_regressions(report_failed, 5.0)
        # O3 -> external_failure only; Oz -> single build failure (NO size/exec/time deltas); Os+LTO -> fixed (0 regs)
        self.assertEqual(len(regs_f), 2)
        by_metric = {r["metric"]: r for r in regs_f}
        self.assertEqual(by_metric["O3 build (cargo + head failed)"]["severity"], "external_failure")
        self.assertEqual(by_metric["Oz build"]["severity"], "failure")
        self.assertNotIn("Oz wasm size", by_metric)
        self.assertNotIn("Oz exec 200L", by_metric)
        self.assertNotIn("Oz clean build", by_metric)

    def test_merge_reports_and_render_markdown_for_shopify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            part1 = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:00:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "shopify": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "target": "wasm32-wasip1",
                        "runner": "python-wasmtime",
                        "size_limit_bytes": 262144,
                        "instr_limit": 11_000_000,
                        "profiles": [
                            {
                                "profile": "O3",
                                "status": "ok",
                                "identical_json": True,
                                "json_mismatches": [],
                                "cargo": {
                                    "status": "ok",
                                    "wasm_size_bytes": 131072,
                                    "gzip_size_bytes": 51200,
                                    "code_bytes": 102400,
                                    "static_instrs": 14000,
                                    "locals": 500,
                                    "exec_3": 45000,
                                    "exec_50": 600000,
                                    "exec_200": 2400000,
                                    "clean_wall_s": 3.5,
                                    "incr_wall_s": 0.6,
                                    "output_matches_cargo": True,
                                    "fallbacks": 0,
                                },
                                "baseline": {
                                    "status": "ok",
                                    "wasm_size_bytes": 143360,
                                    "gzip_size_bytes": 55296,
                                    "code_bytes": 112640,
                                    "static_instrs": 15000,
                                    "locals": 520,
                                    "exec_3": 46000,
                                    "exec_50": 610000,
                                    "exec_200": 2500000,
                                    "clean_wall_s": 1.8,
                                    "incr_wall_s": 0.3,
                                    "output_matches_cargo": True,
                                    "fallbacks": 0,
                                },
                                "head": {
                                    "status": "ok",
                                    "wasm_size_bytes": 139264,
                                    "gzip_size_bytes": 53248,
                                    "code_bytes": 108544,
                                    "static_instrs": 14500,
                                    "locals": 510,
                                    "exec_3": 45500,
                                    "exec_50": 605000,
                                    "exec_200": 2450000,
                                    "clean_wall_s": 1.7,
                                    "incr_wall_s": 0.28,
                                    "output_matches_cargo": True,
                                    "fallbacks": 0,
                                },
                            }
                        ],
                    }
                },
            }
            part2 = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:01:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "shopify": {
                        "status": "failed",
                        "toolchain": "nightly-2026-11-13",
                        "target": "wasm32-wasip1",
                        "runner": "python-wasmtime",
                        "size_limit_bytes": 262144,
                        "instr_limit": 11_000_000,
                        "profiles": [
                            {
                                "profile": "Oz+LTO",
                                "status": "failed",
                                "identical_json": False,
                                "json_mismatches": [],
                                "cargo": {
                                    "status": "ok",
                                    "wasm_size_bytes": 270000,  # > 256 KB -> (!)
                                    "gzip_size_bytes": 90000,
                                    "exec_3": 50000,
                                    "exec_50": 700000,
                                    "exec_200": 12_000_000,  # > 11M -> (!)
                                    "clean_wall_s": 4.0,
                                    "incr_wall_s": 0.7,
                                    "output_matches_cargo": True,
                                    "fallbacks": 0,
                                },
                                "baseline": {
                                    "status": "failed",
                                    "clean_wall_s": 1.0,
                                    "error": "old wasm bug",
                                },
                                "head": {
                                    "status": "failed",
                                    "clean_wall_s": 2.0,
                                    "error": "wasm trap",
                                },
                            }
                        ],
                    }
                },
            }
            (root / "p1.json").write_text(json.dumps(part1), encoding="utf-8")
            (root / "p2.json").write_text(json.dumps(part2), encoding="utf-8")

            combined = bench.merge_reports([root / "p1.json", root / "p2.json"], max_regression_pct=5.0)
            shopify = combined["suites"]["shopify"]
            self.assertEqual(shopify["status"], "failed")
            self.assertEqual([p["profile"] for p in shopify["profiles"]], ["O3", "Oz+LTO"])

            md = bench.render_markdown(combined)
            self.assertIn("### Shopify Function (wasm32-wasip1)", md)
            self.assertIn("`O3`", md)
            self.assertIn("`Oz+LTO`", md)
            self.assertIn("128.0 KB (50%)", md)
            self.assertIn("12,000,000 (!)", md)
            self.assertIn("-2.9% / -3.3% / -1.1% / -0.8% / -2.0% / -5.6% / -6.7%", md)
            self.assertIn("old wasm bug", md)
            self.assertIn("wasm trap", md)
            # Failed Oz+LTO must NOT show bogus +100.0% clean build delta!
            self.assertNotIn("+100.0%", md)


class CraneliftAndBlazeComparisonTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.1.4", "sha": "03e8413000"},
            "head": {"label": "HEAD", "sha": "963d3f2000"},
        }

    def test_validate_compare_list_and_cli_args(self) -> None:
        self.assertEqual(bench.validate_compare_list(""), [])
        self.assertEqual(bench.validate_compare_list("   "), [])
        self.assertEqual(bench.validate_compare_list("cranelift"), ["cranelift"])
        self.assertEqual(bench.validate_compare_list("blaze"), ["blaze"])
        self.assertEqual(bench.validate_compare_list("cranelift,blaze"), ["cranelift", "blaze"])
        self.assertEqual(bench.validate_compare_list(" BLAZE , cranelift , blaze "), ["blaze", "cranelift"])

        for bad in ("llvm", "gcc", "cranelift,gcc", "--compare"):
            with self.assertRaises(ValueError):
                bench.validate_compare_list(bad)

        ap = bench.build_arg_parser()
        default_args = ap.parse_args([])
        self.assertEqual(default_args.compare, "")
        self.assertEqual(default_args.blaze_bin, "")
        parsed = ap.parse_args(["--compare", "cranelift,blaze", "--blaze-bin", "/opt/blaze/blaze"])
        self.assertEqual(parsed.compare, "cranelift,blaze")
        self.assertEqual(parsed.blaze_bin, "/opt/blaze/blaze")

    def test_blaze_helpers_env_unsafe_script_and_seed_home(self) -> None:
        diag = (
            "\x1b[31merror[unsafe-blocked]\x1b[0m: proc-macro `serde_derive` v1.0.229\n"
            "  fix (Run once): blaze build -o realworld.blaze --allow-unsafe-script=serde_derive "
            "--allow-unsafe-script=quote --allow-unsafe-script=serde_derive\n"
        )
        self.assertEqual(
            bench.extract_blaze_unsafe_script_flags(diag),
            ["--allow-unsafe-script=serde_derive", "--allow-unsafe-script=quote"],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            iso_home = root / "iso-home"
            env = bench.blaze_subprocess_env({"PATH": "/usr/bin"}, iso_home)
            self.assertEqual(env["HOME"], str(iso_home))
            self.assertEqual(env["BLAZE_HOME"], str(iso_home / ".blaze"))
            self.assertTrue(env["CARGO_HOME"])
            self.assertTrue(env["RUSTUP_HOME"])

            # Verify clone_blaze_isolated_home symlinks toolchain and copies store/warm-toolchain/env-secret.
            seed = root / "seed"
            (seed / ".blaze" / "toolchain").mkdir(parents=True)
            (seed / ".blaze" / "toolchain" / "manifest").write_text("tc", encoding="utf-8")
            (seed / ".blaze" / "store").mkdir(parents=True)
            (seed / ".blaze" / "store" / "rec1").write_text("r1", encoding="utf-8")
            (seed / ".blaze" / "warm-toolchain").mkdir(parents=True)
            (seed / ".blaze" / "warm-toolchain" / "stamp").write_text("ok", encoding="utf-8")
            (seed / ".blaze" / "env-secret").write_text("sec", encoding="utf-8")

            cloned = bench.clone_blaze_isolated_home(seed, root / "cloned")
            self.assertTrue((cloned / ".blaze" / "toolchain").is_symlink())
            self.assertFalse((cloned / ".blaze" / "store").is_symlink())
            self.assertEqual((cloned / ".blaze" / "store" / "rec1").read_text(encoding="utf-8"), "r1")
            self.assertEqual((cloned / ".blaze" / "env-secret").read_text(encoding="utf-8"), "sec")

            # Verify prepare_blaze_seed_home handles a crashing blaze binary cleanly (e.g., SIGILL).
            bad_blaze = root / "bad-blaze"
            bad_blaze.write_text("#!/bin/sh\nexit 132\n", encoding="utf-8")
            os.chmod(bad_blaze, 0o755)
            seed_out, ver, err = bench.prepare_blaze_seed_home(bad_blaze, root / "work", {"PATH": os.environ.get("PATH", "")})
            self.assertIsNone(seed_out)
            self.assertIsNone(ver)
            self.assertIn("132", err or "")

    def test_run_programs_suite_with_cranelift_and_blaze_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "bench" / "programs").mkdir(parents=True)
            (repo / "bench" / "programs" / "sieve.rs").write_text("fn main() { println!(\"42\"); }\n", encoding="utf-8")

            base_plugin = root / "libbase.dylib"
            head_plugin = root / "libhead.dylib"
            base_plugin.write_bytes(b"p")
            head_plugin.write_bytes(b"p")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": base_plugin}}
            head = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": head_plugin}}

            blaze_bin = root / "fake-blaze"
            blaze_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(blaze_bin, 0o755)
            seed_home = root / "seed-home"
            (seed_home / ".blaze" / "store").mkdir(parents=True)

            seen_cmds: list[tuple[list[str], str | None, str | None]] = []

            def fake_run_timed(cmd, cwd=None, env=None, timeout=None):
                seen_cmds.append((list(cmd), str(cwd) if cwd else None, (env or {}).get("HOME")))
                exe = Path(cmd[0]).name
                if exe == "fake-blaze" and cmd[1] == "build":
                    out_idx = cmd.index("-o") + 1
                    out_bin = Path(cwd) / cmd[out_idx]
                    # Check generated Cargo.toml has [workspace] and src/main.rs exists.
                    toml = (Path(cwd) / "Cargo.toml").read_text(encoding="utf-8")
                    self.assertIn("[workspace]", toml)
                    self.assertTrue((Path(cwd) / "src" / "main.rs").is_file())
                    out_bin.write_text("#!/bin/sh\necho WRONG_BLAZE\n", encoding="utf-8")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 0.15, "cpu_s": 0.10, "stdout": "built", "stderr": ""}
                if "-o" in cmd:
                    out_bin = Path(cmd[cmd.index("-o") + 1])
                    out_bin.write_text("#!/bin/sh\necho 42\n", encoding="utf-8")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 0.4, "cpu_s": 0.3, "stdout": "", "stderr": ""}
                # Runtime execution
                if cmd[0].endswith(".blaze"):
                    return {"returncode": 0, "wall_s": 0.8, "cpu_s": 0.7, "stdout": "WRONG_BLAZE\n", "stderr": ""}
                return {"returncode": 0, "wall_s": 0.1, "cpu_s": 0.1, "stdout": "42\n", "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_run_timed), patch.object(
                bench, "is_cranelift_available", return_value=(True, None)
            ):
                res = bench.run_programs_suite(
                    repo,
                    root / "work-cmp",
                    "nightly-2026-11-13",
                    baseline,
                    head,
                    runtime_runs=2,
                    compare=["cranelift", "blaze"],
                    blaze_bin=blaze_bin,
                    blaze_seed_home=seed_home,
                )

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["compare"], ["cranelift", "blaze"])
            row = res["programs"][0]
            # Blaze stdout mismatch MUST NOT fail core row status or identical_stdout!
            self.assertEqual(row["status"], "ok")
            self.assertTrue(row["identical_stdout"])
            self.assertTrue(row["cranelift"]["compiled"])
            self.assertTrue(row["cranelift"]["output_matches_cargo"])
            self.assertTrue(row["blaze"]["compiled"])
            self.assertFalse(row["blaze"]["output_matches_cargo"])
            self.assertEqual(row["blaze"]["runtime_median_s"], 0.8)

            # Verify Cranelift rustc invocation used -Zcodegen-backend=cranelift.
            clif_cmds = [c for c, _, _ in seen_cmds if "-Zcodegen-backend=cranelift" in c]
            self.assertEqual(len(clif_cmds), 1)
            # Verify Blaze runtime used isolated HOME inside work-cmp.
            blaze_run_homes = [h for c, _, h in seen_cmds if c[0].endswith(".blaze")]
            self.assertTrue(blaze_run_homes)
            for h in blaze_run_homes:
                self.assertIn("work-cmp", h or "")

            # Default compare=() omits comparison keys and Cranelift missing component yields skipped.
            with patch.object(bench, "run_timed", side_effect=fake_run_timed), patch.object(
                bench, "is_cranelift_available", return_value=(False, "component missing")
            ):
                res_default = bench.run_programs_suite(
                    repo, root / "work-def", "nightly-2026-11-13", baseline, head, runtime_runs=1
                )
                res_skip = bench.run_programs_suite(
                    repo,
                    root / "work-skip",
                    "nightly-2026-11-13",
                    baseline,
                    head,
                    runtime_runs=1,
                    compare=["cranelift"],
                )
            self.assertNotIn("cranelift", res_default["programs"][0])
            self.assertNotIn("blaze", res_default["programs"][0])
            self.assertEqual(res_skip["programs"][0]["cranelift"]["status"], "skipped")
            self.assertFalse(res_skip["programs"][0]["cranelift"]["compiled"])

    def test_run_cargo_project_suite_with_cranelift_and_blaze_retry_and_stable_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "realworld"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text('[package]\nname = "realworld"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
            (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            base_plugin = root / "libbase.dylib"
            head_plugin = root / "libhead.dylib"
            base_plugin.write_bytes(b"p")
            head_plugin.write_bytes(b"p")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": base_plugin, "1.100.1": base_plugin}}
            head = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": head_plugin, "1.100.1": head_plugin}}

            blaze_bin = root / "fake-blaze"
            blaze_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(blaze_bin, 0o755)
            seed_home = root / "seed-home"
            (seed_home / ".blaze" / "store").mkdir(parents=True)

            blaze_calls: list[list[str]] = []
            clif_envs: list[dict] = []

            def fake_run_timed(cmd, cwd=None, env=None, timeout=None):
                exe = Path(cmd[0]).name
                if exe == "fake-blaze":
                    blaze_calls.append(list(cmd))
                    if "--allow-unsafe-script=serde_derive" not in cmd:
                        return {
                            "returncode": 1,
                            "wall_s": 0.5,
                            "cpu_s": 0.4,
                            "stdout": "",
                            "stderr": "error[unsafe-blocked]: proc-macro `serde_derive`\n  fix (Run once): blaze build -o realworld.blaze --allow-unsafe-script=serde_derive\n",
                        }
                    out_bin = Path(cwd) / cmd[cmd.index("-o") + 1]
                    out_bin.write_bytes(b"BLAZEBIN")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 1.2, "cpu_s": 1.0, "stdout": "built", "stderr": ""}
                if "build" in cmd and "--release" in cmd:
                    if "-Zcodegen-backend" in cmd:
                        clif_envs.append(dict(env or {}))
                    tdir = Path(env["CARGO_TARGET_DIR"])
                    (tdir / "release").mkdir(parents=True, exist_ok=True)
                    out_bin = tdir / "release" / "realworld"
                    out_bin.write_bytes(b"CARGOBIN")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 2.0, "cpu_s": 1.8, "stdout": "", "stderr": ""}
                # Runtime: simulate Blaze runtime crash while cargo/baseline/head/cranelift match!
                if cmd[0].endswith(".blaze"):
                    return {"returncode": 134, "wall_s": 5.0, "cpu_s": 4.0, "stdout": "", "stderr": "Tier-0 JIT timeout"}
                return {"returncode": 0, "wall_s": 0.25, "cpu_s": 0.2, "stdout": "ok-out\n", "stderr": ""}

            with patch.object(bench, "ensure_toolchain_installed", return_value=True), patch.object(
                bench, "is_cranelift_available", return_value=(True, None)
            ), patch.object(bench, "stripped_size_bytes", return_value=1234), patch.object(
                bench, "run_timed", side_effect=fake_run_timed
            ), patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
                res = bench.run_cargo_project_suite(
                    "realworld",
                    proj,
                    root / "work-rw",
                    "nightly-2026-11-13",
                    baseline,
                    head,
                    binary_name="realworld",
                    leaf_rel_path="src/main.rs",
                    run_binary=True,
                    runtime_runs=2,
                    compare=["cranelift", "blaze"],
                    blaze_bin=blaze_bin,
                    blaze_seed_home=seed_home,
                )

            # Blaze runtime error MUST NOT fail overall suite status or identical_stdout!
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["identical_stdout"])
            self.assertEqual(res["cranelift"]["status"], "ok")
            self.assertEqual(res["cranelift"]["cold_wall_s"], 2.0)
            self.assertEqual(res["cranelift"]["warm_wall_s"], 2.0)
            self.assertEqual(res["cranelift"]["noop_wall_s"], 2.0)
            self.assertTrue(res["cranelift"]["output_matches_cargo"])
            self.assertTrue(all(e.get("CARGO_PROFILE_RELEASE_CODEGEN_BACKEND") == "cranelift" for e in clif_envs))

            # Blaze retried cold build with --allow-unsafe-script=serde_derive, then ran warm + noop = 4 calls.
            self.assertEqual(len(blaze_calls), 4)
            self.assertIn("--allow-unsafe-script=serde_derive", blaze_calls[1])
            self.assertEqual(res["blaze"]["status"], "ok")
            self.assertEqual(res["blaze"]["cold_wall_s"], 1.2)
            self.assertEqual(res["blaze"]["warm_wall_s"], 1.2)
            self.assertEqual(res["blaze"]["noop_wall_s"], 1.2)
            self.assertIn("134", res["blaze"]["runtime_error"] or "")

            # On stable toolchain (1.100.1) without Cranelift component, Cranelift skips gracefully.
            with patch.object(bench, "ensure_toolchain_installed", return_value=True), patch.object(
                bench, "is_cranelift_available", return_value=(False, "not installed for 1.100.1")
            ), patch.object(bench, "stripped_size_bytes", return_value=1234), patch.object(
                bench, "run_timed", side_effect=fake_run_timed
            ), patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
                res_stable = bench.run_cargo_project_suite(
                    "laravel",
                    proj,
                    root / "work-stable",
                    "1.100.1",
                    baseline,
                    head,
                    run_binary=False,
                    compare=["cranelift"],
                )
            self.assertEqual(res_stable["status"], "ok")
            self.assertEqual(res_stable["cranelift"]["status"], "skipped")

    def test_analyze_regressions_ignores_cranelift_and_blaze_failures(self) -> None:
        report = {
            "schema_version": 1,
            "host": {"target": "aarch64-apple-darwin"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "compare": ["cranelift", "blaze"]},
            "suites": {
                "programs": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "programs": [
                        {
                            "name": "sieve",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.5, "binary_size_bytes": 400000, "runtime_median_s": 0.2, "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 410000, "runtime_median_s": 0.22, "runtime_error": None, "output_matches_cargo": True},
                            "head": {"compiled": True, "compile_wall_s": 0.29, "binary_size_bytes": 405000, "runtime_median_s": 0.21, "runtime_error": None, "output_matches_cargo": True},
                            "cranelift": {"status": "failed", "compiled": False, "compile_wall_s": 99.0, "binary_size_bytes": None, "runtime_median_s": None, "runtime_error": "boom", "output_matches_cargo": False, "error": "clif ice"},
                            "blaze": {"status": "failed", "compiled": True, "compile_wall_s": 50.0, "binary_size_bytes": 25000000, "runtime_median_s": 99.0, "runtime_error": "timeout", "output_matches_cargo": False, "error": "blaze fail"},
                        }
                    ],
                },
                "synbench": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "identical_stdout": True,
                    "cargo": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                    "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                    "head": {"status": "ok", "cold_wall_s": 4.9, "warm_wall_s": 0.49, "noop_wall_s": 0.05, "binary_size_bytes": 990000, "runtime_median_s": 0.49, "fallbacks": 0},
                    "cranelift": {"status": "failed", "cold_wall_s": 999.0, "error": "cranelift crash"},
                    "blaze": {"status": "failed", "cold_wall_s": 999.0, "error": "blaze crash"},
                },
            },
        }
        regs = bench.analyze_regressions(report, 5.0)
        self.assertEqual(regs, [])
        self.assertFalse(bench._has_blocking_regressions(regs))

    def test_merge_reports_and_render_markdown_with_and_without_comparisons(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Without comparisons -> exact existing layout preserved.
            plain_report = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:00:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {
                    "programs": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "programs": [
                            {
                                "name": "sieve",
                                "status": "ok",
                                "identical_stdout": True,
                                "cargo": {"compiled": True, "compile_wall_s": 0.5, "binary_size_bytes": 400000, "runtime_median_s": 0.2, "runtime_error": None},
                                "baseline": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 400000, "runtime_median_s": 0.2, "runtime_error": None},
                                "head": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 400000, "runtime_median_s": 0.2, "runtime_error": None},
                            }
                        ],
                    },
                    "synbench": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "identical_stdout": True,
                        "cargo": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 1000000, "fallbacks": 0},
                        "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 4.9, "warm_wall_s": 0.49, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "fallbacks": 0},
                    },
                },
            }
            md_plain = bench.render_markdown(plain_report)
            self.assertNotIn("Comparison compilers", md_plain)
            self.assertIn("| Program | Status | Cargo run | `v0.1.4` run | `HEAD` run |", md_plain)
            self.assertIn("| Metric | `cargo` (LLVM) | `forge v0.1.4` | `forge HEAD` | Head vs Cargo |", md_plain)

            # 2. Multi-target merge with top500 (no compare), Linux (cranelift), macOS (cranelift + blaze).
            shard_no_cmp = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:00:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {"top500": {"status": "ok", "toolchain": "nightly-2026-11-13", "crates": []}},
            }
            linux_clif = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:01:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {
                    "max_regression_pct": 5.0,
                    "compare": ["cranelift"],
                    "comparison_tools": {
                        "cranelift": {
                            "component": "rustc-codegen-cranelift-preview",
                            "toolchain": "nightly-2026-11-13",
                            "version": "rustc 1.102.0-nightly (8eb778d04 2026-11-12)",
                            "available": True,
                        }
                    },
                },
                "suites": {
                    "synbench": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "identical_stdout": True,
                        "cargo": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 4.9, "warm_wall_s": 0.49, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "cranelift": {"status": "ok", "cold_wall_s": 6.0, "warm_wall_s": 0.6, "noop_wall_s": 0.06, "binary_size_bytes": 1400000, "runtime_median_s": 0.9, "output_matches_cargo": True, "fallbacks": 0},
                    }
                },
            }
            macos_both = {
                "schema_version": 1,
                "generated_at": "2026-12-06T12:02:00Z",
                "host": {"target": "aarch64-apple-darwin"},
                "refs": self._base_refs(),
                "config": {
                    "max_regression_pct": 5.0,
                    "compare": ["cranelift", "blaze"],
                    "comparison_tools": {
                        "cranelift": {
                            "component": "rustc-codegen-cranelift-preview",
                            "toolchain": "nightly-2026-11-13",
                            "version": "rustc 1.102.0-nightly (8eb778d04 2026-11-12)",
                            "available": True,
                        },
                        "blaze": {
                            "version": "blaze 0.20261202.1 (src-c3c8603f, nightly-2026-10-27)",
                            "mode": "jit",
                            "available": True,
                        },
                    },
                },
                "suites": {
                    "programs": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "programs": [
                            {
                                "name": "sieve",
                                "status": "ok",
                                "identical_stdout": True,
                                "cargo": {"compiled": True, "compile_wall_s": 0.5, "binary_size_bytes": 400000, "runtime_median_s": 0.15, "runtime_error": None},
                                "baseline": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 400000, "runtime_median_s": 0.18, "runtime_error": None},
                                "head": {"compiled": True, "compile_wall_s": 0.29, "binary_size_bytes": 400000, "runtime_median_s": 0.17, "runtime_error": None},
                                "cranelift": {"status": "ok", "compiled": True, "compile_wall_s": 0.25, "binary_size_bytes": 500000, "runtime_median_s": 0.35, "runtime_error": None, "output_matches_cargo": True},
                                "blaze": {"status": "ok", "compiled": True, "compile_wall_s": 0.13, "binary_size_bytes": 25197264, "runtime_median_s": 0.80, "runtime_error": None, "output_matches_cargo": True},
                            }
                        ],
                    },
                    "synbench": {
                        "status": "ok",
                        "toolchain": "nightly-2026-11-13",
                        "identical_stdout": True,
                        "cargo": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "head": {"status": "ok", "cold_wall_s": 4.9, "warm_wall_s": 0.49, "noop_wall_s": 0.05, "binary_size_bytes": 1000000, "runtime_median_s": 0.5, "fallbacks": 0},
                        "cranelift": {"status": "ok", "cold_wall_s": 6.0, "warm_wall_s": 0.6, "noop_wall_s": 0.06, "binary_size_bytes": 1400000, "runtime_median_s": 0.9, "output_matches_cargo": True, "fallbacks": 0},
                        "blaze": {"status": "ok", "cold_wall_s": 9.5, "warm_wall_s": 1.06, "noop_wall_s": 0.029, "binary_size_bytes": 25197264, "runtime_median_s": 1.05, "output_matches_cargo": True, "fallbacks": 0},
                    },
                },
            }
            (root / "01-top500.json").write_text(json.dumps(shard_no_cmp), encoding="utf-8")
            (root / "02-linux.json").write_text(json.dumps(linux_clif), encoding="utf-8")
            (root / "03-macos.json").write_text(json.dumps(macos_both), encoding="utf-8")

            combined = bench.merge_reports(
                [root / "01-top500.json", root / "02-linux.json", root / "03-macos.json"],
                max_regression_pct=5.0,
            )
            self.assertEqual(combined["config"]["compare"], ["cranelift", "blaze"])
            self.assertIn("cranelift", combined["config"]["comparison_tools"])
            self.assertIn("blaze", combined["config"]["comparison_tools"])
            self.assertEqual(combined["regressions"], [])

            md = bench.render_markdown(combined)
            self.assertIn("Comparison compilers (informational):", md)
            self.assertIn("rustc-codegen-cranelift-preview", md)
            self.assertIn("blaze 0.20261202.1", md)
            # Linux section has Cranelift only
            self.assertIn("| Metric | `cargo` (LLVM) | Cranelift | `forge v0.1.4` | `forge HEAD` |", md)
            # macOS section has Cranelift + Blaze
            self.assertIn("| Program | Status | Cargo run | Cranelift run | Blaze run | `v0.1.4` run | `HEAD` run |", md)
            self.assertIn("| Metric | `cargo` (LLVM) | Cranelift | Blaze | `forge v0.1.4` | `forge HEAD` |", md)


class CompareRebuildFailureStatusTests(unittest.TestCase):
    def _run_compare_rebuild_case(self, clif_fail_steps: set[str], blaze_fail_steps: set[str]) -> dict:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "realworld"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text(
                '[package]\nname = "realworld"\nversion = "0.1.0"\nedition = "2021"\n',
                encoding="utf-8",
            )
            (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            base_plugin = root / "libbase.so"
            head_plugin = root / "libhead.so"
            base_plugin.write_bytes(b"p")
            head_plugin.write_bytes(b"p")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": base_plugin}}
            head = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": head_plugin}}

            blaze_bin = root / "fake-blaze"
            blaze_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(blaze_bin, 0o755)
            seed_home = root / "seed-home"
            (seed_home / ".blaze" / "store").mkdir(parents=True)

            clif_calls = 0
            blaze_calls = 0

            def fake_run_timed(cmd, cwd=None, env=None, timeout=None):
                nonlocal clif_calls, blaze_calls
                exe = Path(cmd[0]).name
                if exe == "fake-blaze":
                    blaze_calls += 1
                    step = ("cold", "warm", "noop")[min(blaze_calls - 1, 2)]
                    if step in blaze_fail_steps:
                        return {
                            "returncode": 1,
                            "wall_s": 0.3,
                            "cpu_s": 0.2,
                            "stdout": "",
                            "stderr": f"blaze {step} boom",
                        }
                    out_bin = Path(cwd) / cmd[cmd.index("-o") + 1]
                    out_bin.write_bytes(b"BLAZEBIN")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 1.2, "cpu_s": 1.0, "stdout": "built", "stderr": ""}

                if "build" in cmd and "--release" in cmd:
                    if "-Zcodegen-backend" in cmd:
                        clif_calls += 1
                        step = ("cold", "warm", "noop")[min(clif_calls - 1, 2)]
                        if step in clif_fail_steps:
                            return {
                                "returncode": 101,
                                "wall_s": 0.4,
                                "cpu_s": 0.3,
                                "stdout": "",
                                "stderr": f"cranelift {step} ice",
                            }
                    tdir = Path(env["CARGO_TARGET_DIR"])
                    (tdir / "release").mkdir(parents=True, exist_ok=True)
                    out_bin = tdir / "release" / "realworld"
                    out_bin.write_bytes(b"CARGOBIN")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "wall_s": 2.0, "cpu_s": 1.8, "stdout": "", "stderr": ""}

                return {"returncode": 0, "wall_s": 0.1, "cpu_s": 0.1, "stdout": "", "stderr": ""}

            with (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "is_cranelift_available", return_value=(True, None)),
                patch.object(bench, "stripped_size_bytes", return_value=1234),
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")),
            ):
                return bench.run_cargo_project_suite(
                    "realworld",
                    proj,
                    root / "work-rw",
                    "nightly-2026-11-13",
                    baseline,
                    head,
                    binary_name="realworld",
                    leaf_rel_path="src/main.rs",
                    run_binary=False,
                    compare=["cranelift", "blaze"],
                    blaze_bin=blaze_bin,
                    blaze_seed_home=seed_home,
                )

    def test_cranelift_and_blaze_warm_rebuild_failures_mark_failed_and_render(self) -> None:
        res = self._run_compare_rebuild_case(clif_fail_steps={"warm"}, blaze_fail_steps={"warm"})
        self.assertEqual(res["status"], "ok")

        c_entry = res["cranelift"]
        self.assertEqual(c_entry["status"], "failed")
        self.assertIsNone(c_entry["warm_wall_s"])
        self.assertIsNotNone(c_entry["noop_wall_s"])
        self.assertTrue((c_entry["error"] or "").startswith("warm rebuild failed:"))
        self.assertIn("cranelift warm ice", c_entry["error"] or "")

        b_entry = res["blaze"]
        self.assertEqual(b_entry["status"], "failed")
        self.assertIsNone(b_entry["warm_wall_s"])
        self.assertIsNotNone(b_entry["noop_wall_s"])
        self.assertTrue((b_entry["error"] or "").startswith("warm rebuild failed:"))
        self.assertIn("blaze warm boom", b_entry["error"] or "")

        report = {
            "schema_version": 1,
            "generated_at": "2026-12-06T16:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": {
                "baseline": {"label": "v0.1.4", "sha": "03e8413000"},
                "head": {"label": "HEAD", "sha": "963d3f2000"},
            },
            "config": {"max_regression_pct": 5.0, "compare": ["cranelift", "blaze"]},
            "suites": {"realworld": res},
        }
        self.assertEqual(bench.analyze_regressions(report, 5.0), [])
        md = bench.render_markdown(report)
        self.assertIn("| Status | ok | **failed** | **failed** | ok | ok | - | - |", md)
        self.assertIn("**Cranelift (informational) failed:** warm rebuild failed: cranelift warm ice", md)
        self.assertIn("**Blaze (informational) failed:** warm rebuild failed: blaze warm boom", md)

    def test_cranelift_and_blaze_noop_rebuild_failures_mark_failed_and_render(self) -> None:
        res = self._run_compare_rebuild_case(clif_fail_steps={"noop"}, blaze_fail_steps={"noop"})
        self.assertEqual(res["status"], "ok")

        c_entry = res["cranelift"]
        self.assertEqual(c_entry["status"], "failed")
        self.assertIsNotNone(c_entry["warm_wall_s"])
        self.assertIsNone(c_entry["noop_wall_s"])
        self.assertTrue((c_entry["error"] or "").startswith("noop rebuild failed:"))
        self.assertIn("cranelift noop ice", c_entry["error"] or "")

        b_entry = res["blaze"]
        self.assertEqual(b_entry["status"], "failed")
        self.assertIsNotNone(b_entry["warm_wall_s"])
        self.assertIsNone(b_entry["noop_wall_s"])
        self.assertTrue((b_entry["error"] or "").startswith("noop rebuild failed:"))
        self.assertIn("blaze noop boom", b_entry["error"] or "")

        report = {
            "schema_version": 1,
            "generated_at": "2026-12-06T16:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": {
                "baseline": {"label": "v0.1.4", "sha": "03e8413000"},
                "head": {"label": "HEAD", "sha": "963d3f2000"},
            },
            "config": {"max_regression_pct": 5.0, "compare": ["cranelift", "blaze"]},
            "suites": {"realworld": res},
        }
        self.assertEqual(bench.analyze_regressions(report, 5.0), [])
        md = bench.render_markdown(report)
        self.assertIn("| Status | ok | **failed** | **failed** | ok | ok | - | - |", md)
        self.assertIn("**Cranelift (informational) failed:** noop rebuild failed: cranelift noop ice", md)
        self.assertIn("**Blaze (informational) failed:** noop rebuild failed: blaze noop boom", md)

    def test_cranelift_and_blaze_warm_and_noop_failures_preserve_first_error(self) -> None:
        res = self._run_compare_rebuild_case(clif_fail_steps={"warm", "noop"}, blaze_fail_steps={"warm", "noop"})
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["cranelift"]["status"], "failed")
        self.assertTrue((res["cranelift"]["error"] or "").startswith("warm rebuild failed:"))
        self.assertEqual(res["blaze"]["status"], "failed")
        self.assertTrue((res["blaze"]["error"] or "").startswith("warm rebuild failed:"))


class LowNoisePrecisionMetricsTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.1.5", "sha": "aaaaaaaaaa"},
            "head": {"label": "HEAD", "sha": "bbbbbbbbbb"},
        }

    def test_run_timed_wait4_per_child_cpu_time_and_thread_isolation(self) -> None:
        # 1. CPU-burning child should report measurable utime + stime == cpu_s.
        burn_cmd = [sys.executable, "-c", "s = 0\nfor i in range(400000): s += i * i\nprint(s)"]
        sleep_cmd = [sys.executable, "-c", "import time; time.sleep(0.18); print('slept')"]

        burn_res = bench.run_timed(burn_cmd, timeout=10)
        self.assertEqual(burn_res["returncode"], 0)
        self.assertIn("utime_s", burn_res)
        self.assertIn("stime_s", burn_res)
        self.assertAlmostEqual(burn_res["cpu_s"], burn_res["utime_s"] + burn_res["stime_s"], places=9)
        self.assertGreater(burn_res["cpu_s"], 0.005)

        # 2. Running a sleeping child concurrently with a CPU-burning child must NOT
        # contaminate the sleeping child's per-child wait4 rusage.
        import concurrent.futures

        heavy_burn_cmd = [sys.executable, "-c", "s = 0\nfor i in range(1200000): s += i * i\nprint(s)"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_sleep = pool.submit(bench.run_timed, sleep_cmd, timeout=10)
            f_burn = pool.submit(bench.run_timed, heavy_burn_cmd, timeout=10)
            r_sleep = f_sleep.result()
            r_burn = f_burn.result()

        self.assertEqual(r_sleep["returncode"], 0)
        self.assertEqual(r_burn["returncode"], 0)
        self.assertGreater(r_sleep["wall_s"], 0.14)
        self.assertLess(r_sleep["cpu_s"], r_sleep["wall_s"] * 0.75)
        self.assertGreater(r_burn["cpu_s"], r_sleep["cpu_s"])

    def test_interleaved_runtime_warmup_per_label_args_and_cpu_distributions(self) -> None:
        seen: list[tuple[str, list[str]]] = []
        round_idx = {"cargo": 0, "baseline": 0, "head": 0}
        wall_seq = {
            "cargo": [0.99, 0.20, 0.21, 0.19, 0.20, 0.22],
            "baseline": [0.99, 0.25, 0.26, 0.24, 0.25, 0.27],
            "head": [0.99, 0.30, 0.31, 0.29, 0.30, 0.32],
        }
        cpu_seq = {
            "cargo": [0.90, 0.18, 0.19, 0.17, 0.18, 0.20],
            "baseline": [0.90, 0.22, 0.23, 0.21, 0.22, 0.24],
            "head": [0.90, 0.27, 0.28, 0.26, 0.27, 0.29],
        }

        def fake_run_timed(cmd, **_kwargs):
            label = Path(cmd[0]).name
            seen.append((label, list(cmd[1:])))
            i = round_idx[label]
            round_idx[label] = i + 1
            return {
                "returncode": 0,
                "timed_out": False,
                "wall_s": wall_seq[label][i],
                "cpu_s": cpu_seq[label][i],
                "utime_s": cpu_seq[label][i],
                "stime_s": 0.0,
                "stdout": "ok\n",
                "stderr": "",
            }

        bins = {"cargo": Path("/fake/cargo"), "baseline": Path("/fake/baseline"), "head": Path("/fake/head")}
        per_args = {"cargo": ["--out", "c.js"], "baseline": ["--out", "b.js"], "head": ["--out", "h.js"]}
        with patch.object(bench, "run_timed", side_effect=fake_run_timed):
            res = bench.interleaved_runtime(bins, [], runs=5, warmup=1, per_label_args=per_args)

        # Warmup round ran first (3 calls) and its 0.99s outlier was NOT recorded.
        self.assertEqual(len(seen), 18)
        self.assertEqual([x[0] for x in seen[:3]], ["cargo", "baseline", "head"])
        self.assertEqual(seen[0][1], ["--out", "c.js"])
        self.assertEqual(seen[1][1], ["--out", "b.js"])
        self.assertEqual(seen[2][1], ["--out", "h.js"])
        self.assertTrue(res["identical_stdout"])
        for label in ("cargo", "baseline", "head"):
            entry = res["runs"][label]
            self.assertEqual(len(entry["samples_s"]), 5)
            self.assertEqual(len(entry["cpu_samples_s"]), 5)
            self.assertNotIn(0.99, entry["samples_s"])
            self.assertIsNotNone(entry["iqr_s"])
            self.assertIsNotNone(entry["mad_s"])
            self.assertIsNotNone(entry["cpu_median_s"])
            self.assertIsNotNone(entry["cpu_iqr_s"])
        self.assertAlmostEqual(res["runs"]["baseline"]["median_s"], 0.25, places=6)
        self.assertAlmostEqual(res["runs"]["baseline"]["cpu_median_s"], 0.22, places=6)

    def test_statistics_mwu_wilcoxon_and_regression_significance_gating(self) -> None:
        # Exact Mann-Whitney U two-sided p-value for completely separated groups:
        # n1=n2=7 -> 2 / C(14, 7) = 2 / 3432
        _, p7 = bench.mann_whitney_u_pvalue([1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17])
        self.assertAlmostEqual(p7, 2.0 / 3432.0, places=9)
        # n1=n2=5 -> 2 / C(10, 5) = 2 / 252
        _, p5 = bench.mann_whitney_u_pvalue([1, 2, 3, 4, 5], [10, 11, 12, 13, 14])
        self.assertAlmostEqual(p5, 2.0 / 252.0, places=9)
        # Identical distributions with ties -> p == 1.0
        _, p_same = bench.mann_whitney_u_pvalue([1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(p_same, 1.0, places=6)
        # Large N normal approximation path (n1=n2=15)
        _, p_large = bench.mann_whitney_u_pvalue([float(i) for i in range(15)], [float(i + 100) for i in range(15)])
        self.assertLess(p_large, 1e-5)

        # Exact Wilcoxon signed-rank two-sided p-value:
        _, wp7 = bench.wilcoxon_signed_rank_pvalue([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        self.assertAlmostEqual(wp7, 2.0 / 128.0, places=9)
        _, wp5 = bench.wilcoxon_signed_rank_pvalue([0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertAlmostEqual(wp5, 2.0 / 32.0, places=9)
        _, wp_tied = bench.wilcoxon_signed_rank_pvalue([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        self.assertAlmostEqual(wp_tied, 2.0 / 128.0, places=9)

        # Case 1: Clean +8% regression (n=7) -> significant regression!
        cmp_clean = bench.compare_timing_samples(
            [1.00, 1.01, 1.00, 0.99, 1.00, 1.01, 1.00],
            [1.08, 1.09, 1.08, 1.07, 1.08, 1.09, 1.08],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_clean["is_regression"])
        self.assertTrue(cmp_clean["statistically_significant"])
        self.assertTrue(cmp_clean["iqr_separated"])

        # Case 2: Paired +8% regression during VM noisy-neighbor drift -> caught via paired Wilcoxon!
        cmp_drift = bench.compare_timing_samples(
            [1.00, 1.01, 1.35, 1.32, 1.02, 1.00, 1.01],
            [1.08, 1.09, 1.46, 1.43, 1.10, 1.08, 1.09],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_drift["is_regression"])
        self.assertEqual(cmp_drift["slower_rounds"], 7)
        self.assertLessEqual(cmp_drift["wilcoxon_p"], 0.05)

        # Case 3: n=5 cleanly separated +8% regression -> caught via MWU (p = 2/252 = 0.0079 <= 0.05)!
        cmp_n5_clean = bench.compare_timing_samples(
            [1.00, 1.01, 1.00, 0.99, 1.00],
            [1.08, 1.09, 1.08, 1.07, 1.08],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_n5_clean["is_regression"])
        self.assertLessEqual(cmp_n5_clean["mwu_p"], 0.05)

        # Case 3b: n=3 cleanly separated regression (MWU min p=0.10 > 0.05, Wilcoxon min p=0.25 > 0.05)
        # -> falls back to strict separation (all paired rounds slower AND min(head) > max(base))!
        cmp_n3_clean = bench.compare_timing_samples(
            [1.000, 1.001, 1.002],
            [2.000, 2.001, 2.002],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_n3_clean["statistically_significant"])
        self.assertTrue(cmp_n3_clean["is_regression"])

        # Case 3c: n=3 overlapping ranges -> NOT significant even if median > threshold!
        cmp_n3_overlap = bench.compare_timing_samples(
            [1.000, 1.001, 1.200],
            [1.100, 1.101, 1.320],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_n3_overlap["above_threshold"])
        self.assertFalse(cmp_n3_overlap["statistically_significant"])
        self.assertFalse(cmp_n3_overlap["is_regression"])

        # Case 4: Noisy macOS VM jitter (+9.5% median shift, mixed signs, overlapping IQR) -> NOT a regression!
        cmp_jitter = bench.compare_timing_samples(
            [0.20, 0.21, 0.24, 0.19, 0.23, 0.20, 0.22],
            [0.23, 0.20, 0.25, 0.23, 0.21, 0.24, 0.19],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_jitter["above_threshold"])
        self.assertFalse(cmp_jitter["is_regression"])
        self.assertFalse(cmp_jitter["statistically_significant"])
        self.assertIn("statistically insignificant", cmp_jitter["filter_reason"] or "")

        # Case 5a: Fast metric `bun startup` (4.6 ms -> 5.75 ms, +25%, +1.15 ms, 7 cleanly separated samples, p < 0.01)
        # -> MUST be flagged as a real regression (not hidden behind blanket 2 ms floor)!
        cmp_fast_sig = bench.compare_timing_samples(
            [0.0046, 0.0047, 0.0046, 0.0045, 0.0046, 0.0047, 0.0046],
            [0.00575, 0.00585, 0.00575, 0.00565, 0.00575, 0.00585, 0.00575],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_fast_sig["above_threshold"])
        self.assertTrue(cmp_fast_sig["statistically_significant"])
        self.assertTrue(cmp_fast_sig["above_noise_floor"])
        self.assertTrue(cmp_fast_sig["is_regression"])
        self.assertLess(cmp_fast_sig["mwu_p"], 0.01)

        # Case 5b: Fast metric `bun startup` (3.84 ms vs 4.64 ms, overlapping noisy samples, p > 0.05)
        # -> FILTERED as noisy/insignificant!
        cmp_fast_noisy = bench.compare_timing_samples(
            [0.0034, 0.00384, 0.0048, 0.0036, 0.0049, 0.0038, 0.0047],
            [0.00464, 0.0037, 0.0051, 0.0047, 0.0039, 0.00464, 0.0035],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_fast_noisy["above_threshold"])
        self.assertFalse(cmp_fast_noisy["statistically_significant"])
        self.assertFalse(cmp_fast_noisy["is_regression"])
        self.assertGreater(cmp_fast_noisy["mwu_p"], 0.05)
        self.assertIn("statistically insignificant", cmp_fast_noisy["filter_reason"] or "")

        # Case 5c: Sub-0.25ms timer quantization artifact (1.0 ms -> 1.1 ms, +10%, +0.10 ms)
        # -> still filtered by the 0.25 ms timer-resolution floor!
        cmp_sub_quarter_ms = bench.compare_timing_samples(
            [0.0010] * 7,
            [0.0011] * 7,
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_sub_quarter_ms["above_threshold"])
        self.assertTrue(cmp_sub_quarter_ms["statistically_significant"])
        self.assertFalse(cmp_sub_quarter_ms["above_noise_floor"])
        self.assertFalse(cmp_sub_quarter_ms["is_regression"])
        self.assertIn("0.25 ms noise floor", cmp_sub_quarter_ms["filter_reason"] or "")

        # Case 6: Real `bun -e 0` regression (5.0 ms -> 8.5 ms, +70%, +3.5 ms) -> flagged!
        cmp_real_startup = bench.compare_timing_samples(
            [0.0050, 0.0051, 0.0050, 0.0050, 0.0051, 0.0050, 0.0050],
            [0.0085, 0.0086, 0.0085, 0.0084, 0.0086, 0.0085, 0.0085],
            max_regression_pct=5.0,
            abs_noise_floor_s=0.002,
        )
        self.assertTrue(cmp_real_startup["is_regression"])

    def test_cachegrind_parsing_detection_and_temp_file_cleanup(self) -> None:
        # 1. Header-top summary (Valgrind 3.22+ with --cache-sim=no)
        out_v322 = "desc: I1 cache:\ncmd: ./sieve\nevents: Ir\nsummary: 412891032\nfl=sieve.rs\nfn=main\n1 412891032\n"
        self.assertEqual(bench.parse_cachegrind_ir(out_v322), 412891032)

        # 2. Multi-event file with summary at bottom and Ir not at column 0
        out_multi = "events: D1mr Ir Dw\nfl=a.rs\nfn=f\n1 10 987654321 5\nsummary: 100 987654321 50\n"
        self.assertEqual(bench.parse_cachegrind_ir(out_multi), 987654321)

        # 3. Stderr fallback when output file lacks summary
        stderr_txt = "==4321== Cachegrind, a high-precision tracing profiler\n==4321== I refs:       12,345,678\n"
        self.assertEqual(bench.parse_cachegrind_ir("", stderr_txt), 12345678)
        self.assertIsNone(bench.parse_cachegrind_ir("garbage", "no refs here"))

        # 4. Detection on Linux x86-64 with and without --cache-sim, and non-Linux auto skip
        with (
            patch.object(bench, "is_linux_x86_64", return_value=True),
            patch.object(bench.shutil, "which", return_value="/usr/bin/valgrind"),
            patch.object(
                bench.subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, "valgrind-3.22.0\n", ""),
                    subprocess.CompletedProcess([], 0, "  --cache-sim=no|yes\n  --branch-sim=no|yes\n", ""),
                ],
            ),
        ):
            cfg = bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="auto", timeout_s=45)
        self.assertTrue(cfg["available"])
        self.assertTrue(cfg["cache_sim_disabled"])
        self.assertEqual(cfg["version"], "valgrind-3.22.0")
        self.assertEqual(cfg["timeout_s"], 45)

        with patch.object(bench, "is_linux_x86_64", return_value=False):
            cfg_mac = bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="auto")
        self.assertFalse(cfg_mac["available"])
        self.assertIn("Linux x86-64", cfg_mac["reason"] or "")

        cfg_off = bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="off")
        self.assertFalse(cfg_off["available"])

        # 5. measure_cachegrind_ir writes temp file, parses Ir, and unlinks temp file on success & timeout
        created_files: list[Path] = []

        def fake_cg_ok(cmd, **_kwargs):
            out_arg = next(a for a in cmd if a.startswith("--cachegrind-out-file="))
            out_path = Path(out_arg.split("=", 1)[1])
            created_files.append(out_path)
            self.assertIn("--cache-sim=no", cmd)
            out_path.write_text("events: Ir\nsummary: 555111222\n", encoding="utf-8")
            return {"returncode": 0, "timed_out": False, "wall_s": 0.4, "cpu_s": 0.35, "stdout": "", "stderr": ""}

        with patch.object(bench, "run_timed", side_effect=fake_cg_ok):
            cg_res = bench.measure_cachegrind_ir(Path("/fake/bin"), [], cfg)
        self.assertEqual(cg_res["ir"], 555111222)
        self.assertIsNone(cg_res["error"])
        self.assertFalse(created_files[-1].exists(), "cachegrind temp file must be unlinked after success")

        def fake_cg_timeout(cmd, **_kwargs):
            out_arg = next(a for a in cmd if a.startswith("--cachegrind-out-file="))
            out_path = Path(out_arg.split("=", 1)[1])
            created_files.append(out_path)
            out_path.write_text("partial", encoding="utf-8")
            return {"returncode": 124, "timed_out": True, "wall_s": 45.0, "cpu_s": 44.0, "stdout": "", "stderr": "[timeout]"}

        with patch.object(bench, "run_timed", side_effect=fake_cg_timeout):
            cg_to = bench.measure_cachegrind_ir(Path("/fake/bin"), [], cfg)
        self.assertIsNone(cg_to["ir"])
        self.assertIn("timeout", cg_to["error"] or "")
        self.assertFalse(created_files[-1].exists(), "cachegrind temp file must be unlinked after timeout")

    def test_programs_and_cargo_suites_collect_parallel_cachegrind_ir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "bench" / "programs").mkdir(parents=True)
            (repo / "bench" / "programs" / "sieve.rs").write_text("fn main() {}\n", encoding="utf-8")
            proj = root / "synbench"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text('[package]\nname = "synbench"\nversion = "0.1.0"\n', encoding="utf-8")
            (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            p_file = root / "libforge.so"
            p_file.write_bytes(b"p")
            bundle = {"forge_bin": root / "forge", "plugins": {"nightly-2026-11-13": p_file}}
            cg_cfg = {"available": True, "bin": "/usr/bin/valgrind", "cache_sim_disabled": True, "timeout_s": 30}

            def fake_run_timed(cmd, cwd=None, env=None, timeout=None):
                if cmd[0] == "/usr/bin/valgrind":
                    out_arg = next(a for a in cmd if a.startswith("--cachegrind-out-file="))
                    out_path = Path(out_arg.split("=", 1)[1])
                    bin_str = cmd[cmd.index("--") + 1]
                    ir = 100_000_000 if "cargo" in bin_str else (105_000_000 if "baseline" in bin_str else 104_000_000)
                    out_path.write_text(f"events: Ir\nsummary: {ir}\n", encoding="utf-8")
                    return {"returncode": 0, "timed_out": False, "wall_s": 0.2, "cpu_s": 0.2, "stdout": "", "stderr": ""}
                if "-o" in cmd:
                    out_bin = Path(cmd[cmd.index("-o") + 1])
                    out_bin.write_bytes(b"ELF")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "timed_out": False, "wall_s": 0.3, "cpu_s": 0.25, "stdout": "", "stderr": ""}
                if "build" in cmd and "--release" in cmd:
                    tdir = Path(env["CARGO_TARGET_DIR"])
                    (tdir / "release").mkdir(parents=True, exist_ok=True)
                    out_bin = tdir / "release" / "synbench"
                    out_bin.write_bytes(b"ELF")
                    os.chmod(out_bin, 0o755)
                    return {"returncode": 0, "timed_out": False, "wall_s": 1.0, "cpu_s": 0.9, "stdout": "", "stderr": ""}
                return {"returncode": 0, "timed_out": False, "wall_s": 0.12, "cpu_s": 0.10, "stdout": "ok\n", "stderr": ""}

            with (
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "stripped_size_bytes", return_value=500),
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")),
            ):
                prog_res = bench.run_programs_suite(
                    repo, root / "w-prog", "nightly-2026-11-13", bundle, bundle, runtime_runs=3, cachegrind=cg_cfg
                )
                syn_res = bench.run_cargo_project_suite(
                    "synbench",
                    proj,
                    root / "w-syn",
                    "nightly-2026-11-13",
                    bundle,
                    bundle,
                    binary_name="synbench",
                    run_binary=True,
                    runtime_runs=3,
                    cachegrind=cg_cfg,
                )

            row = prog_res["programs"][0]
            self.assertEqual(row["cargo"]["cachegrind_ir"], 100_000_000)
            self.assertEqual(row["baseline"]["cachegrind_ir"], 105_000_000)
            self.assertEqual(row["head"]["cachegrind_ir"], 104_000_000)
            self.assertEqual(len(row["head"]["runtime_cpu_samples_s"]), 3)
            self.assertIn("runtime_stats", row)

            self.assertEqual(syn_res["cargo"]["cachegrind_ir"], 100_000_000)
            self.assertEqual(syn_res["baseline"]["cachegrind_ir"], 105_000_000)
            self.assertEqual(syn_res["head"]["cachegrind_ir"], 104_000_000)
            self.assertIn("runtime_stats", syn_res)

    def test_analyze_report_findings_cpu_steal_ir_gating_noise_floor_and_markdown(self) -> None:
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-07T06:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {
                "max_regression_pct": 5.0,
                "max_ir_regression_pct": 2.0,
                "abs_noise_floor_ms": 2.0,
                "precision_tools": {
                    "cachegrind": {"available": True, "version": "valgrind-3.22.0", "cache_sim_disabled": True}
                },
            },
            "suites": {
                "programs": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "programs": [
                        # 1. VM CPU steal on wall (+12%), but CPU flat (+0.4%) and Ir flat (0%) -> NOISE ONLY!
                        {
                            "name": "nbody",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.4, "binary_size_bytes": 100000, "runtime_median_s": 0.20, "runtime_cpu_median_s": 0.20, "cachegrind_ir": 400_000_000, "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.200, "runtime_samples_s": [0.200] * 7,
                                "runtime_cpu_median_s": 0.200, "runtime_cpu_samples_s": [0.200, 0.201, 0.199, 0.200, 0.200, 0.201, 0.200],
                                "cachegrind_ir": 410_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                            "head": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.224, "runtime_samples_s": [0.224] * 7,
                                "runtime_cpu_median_s": 0.201, "runtime_cpu_samples_s": [0.201, 0.201, 0.200, 0.201, 0.201, 0.200, 0.201],
                                "cachegrind_ir": 410_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                        },
                        # 2. Deterministic Ir regression (+3.0% > 2.0%) even though CPU delta is only +1.5% -> REAL REGRESSION!
                        {
                            "name": "sieve",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.4, "binary_size_bytes": 100000, "runtime_median_s": 0.20, "runtime_cpu_median_s": 0.20, "cachegrind_ir": 300_000_000, "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.200, "runtime_samples_s": [0.200] * 7,
                                "runtime_cpu_median_s": 0.200, "runtime_cpu_samples_s": [0.200] * 7,
                                "cachegrind_ir": 300_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                            "head": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.203, "runtime_samples_s": [0.203] * 7,
                                "runtime_cpu_median_s": 0.203, "runtime_cpu_samples_s": [0.203] * 7,
                                "cachegrind_ir": 309_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                        },
                        # 3. Noisy CPU jitter (+9.5% median, mixed signs, overlapping IQR, Ir 0%) -> NOISE ONLY!
                        {
                            "name": "matmul",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.4, "binary_size_bytes": 100000, "runtime_median_s": 0.20, "runtime_cpu_median_s": 0.20, "cachegrind_ir": 500_000_000, "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.21, "runtime_samples_s": [0.20, 0.21, 0.24, 0.19, 0.23, 0.20, 0.22],
                                "runtime_cpu_median_s": 0.21, "runtime_cpu_samples_s": [0.20, 0.21, 0.24, 0.19, 0.23, 0.20, 0.22],
                                "cachegrind_ir": 500_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                            "head": {
                                "compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000,
                                "runtime_median_s": 0.23, "runtime_samples_s": [0.23, 0.20, 0.25, 0.23, 0.21, 0.24, 0.19],
                                "runtime_cpu_median_s": 0.23, "runtime_cpu_samples_s": [0.23, 0.20, 0.25, 0.23, 0.21, 0.24, 0.19],
                                "cachegrind_ir": 500_000_000, "runtime_error": None, "output_matches_cargo": True,
                            },
                        },
                    ],
                },
                "synbench": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "identical_stdout": True,
                    "cargo": {"status": "ok", "cold_wall_s": 10.0, "warm_wall_s": 1.0, "noop_wall_s": 0.05, "binary_size_bytes": 1_000_000, "runtime_median_s": 0.50, "runtime_cpu_median_s": 0.49, "cachegrind_ir": 1_200_000_000, "fallbacks": 0},
                    "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.004, "binary_size_bytes": 1_000_000, "runtime_median_s": 0.50, "runtime_cpu_median_s": 0.49, "runtime_cpu_samples_s": [0.49] * 7, "cachegrind_ir": 1_250_000_000, "fallbacks": 0},
                    "head": {"status": "ok", "cold_wall_s": 4.9, "warm_wall_s": 0.49, "noop_wall_s": 0.0048, "binary_size_bytes": 1_000_000, "runtime_median_s": 0.50, "runtime_cpu_median_s": 0.49, "runtime_cpu_samples_s": [0.49] * 7, "cachegrind_ir": 1_250_000_000, "fallbacks": 0},
                },
                "ripgrep": {
                    "status": "ok",
                    "toolchain": "1.100.1",
                    "identical_stdout": True,
                    "cargo": {"status": "ok", "cold_wall_s": 20.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 5_000_000, "stripped_size_bytes": 3_800_000, "fallbacks": 0, "runtime_median_s": 0.0050, "output_matches_cargo": True},
                    "baseline": {
                        "status": "ok", "cold_wall_s": 12.0, "warm_wall_s": 0.6, "noop_wall_s": 0.05,
                        "binary_size_bytes": 4_800_000, "stripped_size_bytes": 3_600_000, "fallbacks": 0,
                        "runtime_median_s": 0.00384, "runtime_samples_s": [0.0034, 0.00384, 0.0048, 0.0036, 0.0049, 0.0038, 0.0047],
                        "output_matches_cargo": True,
                    },
                    "head": {
                        "status": "ok", "cold_wall_s": 11.8, "warm_wall_s": 0.59, "noop_wall_s": 0.05,
                        "binary_size_bytes": 4_800_000, "stripped_size_bytes": 3_600_000, "fallbacks": 0,
                        # Overlapping noisy runtime jitter (3.84 ms -> 4.64 ms, p > 0.05) -> MUST be filtered as noise!
                        "runtime_median_s": 0.00464, "runtime_samples_s": [0.00464, 0.0037, 0.0051, 0.0047, 0.0039, 0.00464, 0.0035],
                        "output_matches_cargo": True,
                    },
                },
            },
        }

        regs, noisy = bench.analyze_report_findings(report, 5.0)
        # ONLY sieve's deterministic +3.0% Ir increase should be flagged as a real regression!
        self.assertEqual(len(regs), 1, f"expected only sieve Ir regression, got {regs}")
        self.assertEqual(regs[0]["metric"], "sieve instructions (Ir)")
        self.assertEqual(regs[0]["delta_pct"], 3.0)

        # nbody wall steal, matmul noisy CPU jitter, and ripgrep +0.8ms jitter should all be in noisy_deltas!
        noisy_metrics = {n["metric"] for n in noisy}
        self.assertIn("nbody runtime (wall)", noisy_metrics)
        self.assertIn("matmul runtime (CPU)", noisy_metrics)
        self.assertIn("runtime", noisy_metrics)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "core.json"
            p.write_text(json.dumps(report), encoding="utf-8")
            merged = bench.merge_reports([p], max_regression_pct=5.0)
        self.assertEqual(len(merged["regressions"]), 1)
        self.assertEqual(len(merged["noisy_deltas"]), 3)

        md = bench.render_markdown(merged)
        self.assertIn("Precision metrics:", md)
        self.assertIn("valgrind-3.22.0", md)
        self.assertIn("## Noisy / Insignificant Timing Deltas (informational)", md)
        self.assertIn("sieve instructions (Ir)", md)
        self.assertIn("| Runtime CPU (median) |", md)
        self.assertIn("| Instructions (`Ir`) | 1,200,000,000 | 1,250,000,000 | 1,250,000,000 |", md)
        # Sub-2ms single-sample no-op rebuild (+20%, +0.8 ms) and noisy ripgrep runtime (+20.8%) use (~) instead of :warning:,
        # and nbody wall +12.0% (where CPU time governs and is flat) MUST show (~) instead of :warning:!
        self.assertIn("+20.0% (~)", md)
        self.assertIn("+20.8% (~)", md)
        self.assertIn("+12.0% (~)", md)
        self.assertNotIn("+12.0% :warning:", md)

    def test_noise_floor_three_cases_fast_sig_fast_noisy_and_single_sample_noop(self) -> None:
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-07T06:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "abs_noise_floor_ms": 2.0},
            "suites": {
                "synbench": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "identical_stdout": True,
                    "cargo": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.018, "noop_wall_s": 0.018, "binary_size_bytes": 1000, "fallbacks": 0},
                    # Case 3: Single-sample warm/no-op rebuild (18.0 ms -> 19.4 ms, +1.4 ms < 2.0 ms) -> filtered by 2.0 ms floor!
                    "baseline": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.0180, "noop_wall_s": 0.0180, "binary_size_bytes": 1000, "fallbacks": 0},
                    "head": {"status": "ok", "cold_wall_s": 5.0, "warm_wall_s": 0.0194, "noop_wall_s": 0.0194, "binary_size_bytes": 1000, "fallbacks": 0},
                },
                "kernels": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "runs": 7,
                    "kernel_count": 2,
                    "checksum_identical_count": 2,
                    "all_checksums_identical": True,
                    "build": {
                        "cargo": {"status": "ok", "compile_wall_s": 5.0, "binary_size_bytes": 1_000_000, "fallbacks": 0},
                        "baseline": {"status": "ok", "compile_wall_s": 3.0, "binary_size_bytes": 950_000, "fallbacks": 0},
                        "head": {"status": "ok", "compile_wall_s": 3.0, "binary_size_bytes": 950_000, "fallbacks": 0},
                    },
                    "kernels": [
                        {
                            "name": "crc32",
                            "iters": 10000,
                            "status": "ok",
                            "checksum": "aaaa",
                            "checksum_identical": True,
                            "cargo": {"median_s": 0.0046, "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                            # Case 1: fast significant regression (4.6 ms -> 5.75 ms, +25%, +1.15 ms, 7 separated samples, p < 0.01) -> FLAGGED!
                            "baseline": {"median_s": 0.0046, "samples_s": [0.0046, 0.0047, 0.0046, 0.0045, 0.0046, 0.0047, 0.0046], "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                            "head": {"median_s": 0.00575, "samples_s": [0.00575, 0.00585, 0.00575, 0.00565, 0.00575, 0.00585, 0.00575], "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                        },
                        {
                            "name": "memchr",
                            "iters": 30000,
                            "status": "ok",
                            "checksum": "bbbb",
                            "checksum_identical": True,
                            "cargo": {"median_s": 0.00384, "checksum": "bbbb", "checksum_matches_cargo": True, "error": None},
                            # Case 2: overlapping noisy samples (3.84 ms -> 4.64 ms, p > 0.05) -> FILTERED as noisy!
                            "baseline": {"median_s": 0.00384, "samples_s": [0.0034, 0.00384, 0.0048, 0.0036, 0.0049, 0.0038, 0.0047], "checksum": "bbbb", "checksum_matches_cargo": True, "error": None},
                            "head": {"median_s": 0.00464, "samples_s": [0.00464, 0.0037, 0.0051, 0.0047, 0.0039, 0.00464, 0.0035], "checksum": "bbbb", "checksum_matches_cargo": True, "error": None},
                        },
                    ],
                },
            },
        }
        regs, noisy = bench.analyze_report_findings(report, 5.0)
        self.assertEqual([r["metric"] for r in regs], ["crc32 runtime"])
        noisy_by_metric = {n["metric"]: n["detail"] for n in noisy}
        self.assertIn("memchr runtime", noisy_by_metric)
        self.assertIn("statistically insignificant", noisy_by_metric["memchr runtime"])
        self.assertIn("warm rebuild", noisy_by_metric)
        self.assertIn("2.0 ms noise floor", noisy_by_metric["warm rebuild"])
        md = bench.render_markdown(report)
        self.assertIn("+25.0% :warning:", md)
        self.assertIn("+20.8% (~)", md)
        self.assertIn("+7.8% (~)", md)

    def test_cachegrind_head_timeout_records_regression_and_single_worker_catches_oserror(self) -> None:
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-07T06:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "max_ir_regression_pct": 2.0},
            "suites": {
                "programs": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "programs": [
                        {
                            "name": "binary_trees",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.4, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": 800_000_000, "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": 810_000_000, "runtime_error": None, "output_matches_cargo": True},
                            "head": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": None, "cachegrind_error": "cachegrind timeout after 300s", "runtime_error": None, "output_matches_cargo": True},
                        },
                        {
                            "name": "both_timed_out",
                            "status": "ok",
                            "identical_stdout": True,
                            "cargo": {"compiled": True, "compile_wall_s": 0.4, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": None, "cachegrind_error": "cachegrind timeout after 300s", "runtime_error": None, "output_matches_cargo": True},
                            "baseline": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": None, "cachegrind_error": "cachegrind timeout after 300s", "runtime_error": None, "output_matches_cargo": True},
                            "head": {"compiled": True, "compile_wall_s": 0.3, "binary_size_bytes": 100000, "runtime_median_s": 0.5, "runtime_cpu_median_s": 0.5, "cachegrind_ir": None, "cachegrind_error": "cachegrind timeout after 300s", "runtime_error": None, "output_matches_cargo": True},
                        },
                    ],
                }
            },
        }
        regs, _ = bench.analyze_report_findings(report, 5.0)
        self.assertEqual(len(regs), 1)
        self.assertEqual(regs[0]["metric"], "binary_trees instructions (Ir)")
        self.assertEqual(regs[0]["head"], "timeout")
        self.assertIn("head timed out under Cachegrind while baseline completed", regs[0]["detail"])

        # Nit 3: single-worker path of measure_cachegrind_ir_batch catches OSError without aborting remaining tasks.
        cg_cfg = {"available": True, "bin": "/usr/bin/valgrind", "timeout_s": 300}
        tasks = [
            ("bad", Path("/bad"), [], None, None),
            ("good", Path("/good"), [], None, None),
        ]

        def fake_measure(bin_path, _args, _cfg, **_kwargs):
            if bin_path == Path("/bad"):
                raise OSError("disk full")
            return {"ir": 424242, "wall_s": 0.1, "error": None}

        with patch.object(bench, "measure_cachegrind_ir", side_effect=fake_measure):
            res = bench.measure_cachegrind_ir_batch(tasks, cg_cfg, max_workers=1)
        self.assertIsNone(res["bad"]["ir"])
        self.assertIn("OSError: disk full", res["bad"]["error"] or "")
        self.assertEqual(res["good"]["ir"], 424242)

    def test_run_timed_invalid_utf8_and_grandchild_holding_pipe_preserves_partial_output(self) -> None:
        # Should-fix 3: invalid UTF-8 bytes on stdout/stderr are decoded with replacement, not dropped to "".
        cmd_utf8 = [
            sys.executable,
            "-c",
            "import sys; sys.stdout.buffer.write(b'ok-\\xff\\xfe-end\\n'); sys.stderr.buffer.write(b'err-\\x80-end\\n')",
        ]
        res_utf8 = bench.run_timed(cmd_utf8, timeout=10)
        self.assertEqual(res_utf8["returncode"], 0)
        self.assertEqual(res_utf8["stdout"], "ok-\ufffd\ufffd-end\n")
        self.assertEqual(res_utf8["stderr"], "err-\ufffd-end\n")

        # Should-fix 4: child prints 'early\n' and spawns a sleeping grandchild holding stdout open.
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "gc.pid"
            child_code = (
                "import subprocess, sys, pathlib\n"
                "sys.stdout.write('early\\n')\n"
                "sys.stdout.flush()\n"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], stdout=sys.stdout, stderr=subprocess.DEVNULL)\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            )
            t0 = time.monotonic()
            res_gc = bench.run_timed([sys.executable, "-c", child_code], timeout=10, drain_timeout=0.3)
            elapsed = time.monotonic() - t0
            try:
                self.assertEqual(res_gc["returncode"], 0)
                self.assertEqual(res_gc["stdout"], "early\n")
                self.assertLess(elapsed, 2.5)
            finally:
                if pid_file.is_file():
                    try:
                        os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
                    except (OSError, ValueError):
                        pass

    def test_pair_stats_respect_configured_thresholds_in_direct_and_merged_reports(self) -> None:
        base_e = {"runtime_samples_s": [1.00, 1.01, 1.00, 0.99, 1.00, 1.01, 1.00]}
        head_e = {"runtime_samples_s": [1.10, 1.11, 1.10, 1.09, 1.10, 1.11, 1.10]}
        stats_5 = bench._compute_pair_stats(base_e, head_e, max_regression_pct=5.0, abs_noise_floor_s=0.002)
        stats_15 = bench._compute_pair_stats(base_e, head_e, max_regression_pct=15.0, abs_noise_floor_s=0.002)
        self.assertTrue(stats_5["wall"]["is_regression"])
        self.assertFalse(stats_15["wall"]["is_regression"])

        report = {
            "schema_version": 1,
            "generated_at": "2026-12-07T06:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "abs_noise_floor_ms": 2.0},
            "suites": {
                "ripgrep": {
                    "status": "ok",
                    "toolchain": "1.100.1",
                    "cargo": {"status": "ok", "cold_wall_s": 100.0, "fallbacks": 0},
                    "baseline": {
                        "status": "ok", "cold_wall_s": 100.0, "fallbacks": 0,
                        "runtime_median_s": 1.0, "runtime_samples_s": base_e["runtime_samples_s"],
                    },
                    "head": {
                        "status": "ok", "cold_wall_s": 100.0, "fallbacks": 0,
                        "runtime_median_s": 1.1, "runtime_samples_s": head_e["runtime_samples_s"],
                    },
                    "runtime_stats": stats_5,
                },
                "kernels": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "runs": 7,
                    "kernel_count": 1,
                    "checksum_identical_count": 1,
                    "all_checksums_identical": True,
                    "build": {
                        "cargo": {"status": "ok", "fallbacks": 0},
                        "baseline": {"status": "ok", "fallbacks": 0},
                        "head": {"status": "ok", "fallbacks": 0},
                    },
                    "kernels": [
                        {
                            "name": "sha256",
                            "status": "ok",
                            "checksum": "aaaa",
                            "checksum_identical": True,
                            "cargo": {"median_s": 1.0, "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                            "baseline": {"median_s": 1.0, "samples_s": base_e["runtime_samples_s"], "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                            "head": {"median_s": 1.1, "samples_s": head_e["runtime_samples_s"], "checksum": "aaaa", "checksum_matches_cargo": True, "error": None},
                            "runtime_stats": stats_5,
                        }
                    ],
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rust-apps.json"
            p.write_text(json.dumps(report), encoding="utf-8")
            merged = bench.merge_reports([p], max_regression_pct=15.0)
        self.assertEqual(merged["regressions"], [])
        self.assertFalse(merged["suites"]["ripgrep"]["runtime_stats"]["wall"]["is_regression"])
        self.assertFalse(merged["suites"]["kernels"]["kernels"][0]["runtime_stats"]["wall"]["is_regression"])

    def test_cli_precision_args_and_validation(self) -> None:
        ap = bench.build_arg_parser()
        args = ap.parse_args([])
        self.assertEqual(args.runtime_runs, bench.DEFAULT_RUNTIME_RUNS)
        self.assertEqual(args.cachegrind, "auto")
        self.assertEqual(args.cachegrind_timeout, 300)
        self.assertEqual(bench.DEFAULT_CACHEGRIND_TIMEOUT, 300)
        self.assertEqual(args.max_ir_regression, bench.DEFAULT_MAX_IR_REGRESSION_PCT)
        self.assertEqual(args.noise_floor_ms, bench.DEFAULT_ABS_NOISE_FLOOR_MS)

        self.assertEqual(bench.validate_noise_floor_ms(0), 0.0)
        self.assertEqual(bench.validate_noise_floor_ms(2.5), 2.5)
        for bad in (-1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                bench.validate_noise_floor_ms(bad)
        self.assertEqual(bench.validate_cachegrind_mode("AUTO"), "auto")
        with self.assertRaises(ValueError):
            bench.validate_cachegrind_mode("invalid")


class PoquelinSuiteTests(unittest.TestCase):
    def _make_fake_poquelin_repo(self, root: Path) -> Path:
        repo = root / "fake-poquelin"
        (repo / "crates" / "poquelin" / "src").mkdir(parents=True, exist_ok=True)
        (repo / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["crates/poquelin"]\n',
            encoding="utf-8",
        )
        (repo / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
        (repo / bench.POQUELIN_BODY_EDIT_REL_PATH).write_text(
            "fn describe_too_large(what: &str, size: usize, limit: usize) -> String {\n"
            f"    {bench.POQUELIN_BODY_EDIT_NEEDLE}\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / bench.POQUELIN_IFACE_EDIT_REL_PATH).write_text(
            f"{bench.POQUELIN_IFACE_EDIT_NEEDLE} // \"poquelin\"\n",
            encoding="utf-8",
        )
        return repo

    def test_poquelin_config_cli_and_workflow_validation(self) -> None:
        self.assertIn("poquelin", bench.ALL_SUITES)
        self.assertEqual(bench.validate_suite_list("poquelin"), ["poquelin"])
        self.assertIn("poquelin", bench.validate_suite_list("all"))
        self.assertEqual(bench.validate_suite_list("external"), ["laravel", "freya"])
        self.assertEqual(bench.POQUELIN_REPO_URL, "https://gitlab.com/akanoa-test/poquelin.git")
        self.assertRegex(bench.DEFAULT_POQUELIN_REF, r"^[0-9a-f]{40}$")
        self.assertTrue(bench.DEFAULT_POQUELIN_REF.startswith("f77e110"))
        self.assertEqual(
            bench.POQUELIN_SCENARIOS,
            (
                "cold-build",
                "noop",
                "edit-build-body",
                "edit-build-iface",
                "first-test-build",
                "edit-test-build",
                "release",
                "second-checkout",
                "edit-first-after-worktree",
                "edit-second-after-worktree",
            ),
        )

        ap = bench.build_arg_parser()
        args = ap.parse_args(
            [
                "--only",
                "poquelin",
                "--poquelin-ref",
                bench.DEFAULT_POQUELIN_REF,
                "--poquelin-noop-runs",
                "4",
                "--poquelin-edit-runs",
                "3",
                "--poquelin-test-edit-runs",
                "2",
            ]
        )
        self.assertEqual(bench.validate_suite_list(args.suites), ["poquelin"])
        self.assertEqual(args.poquelin_ref, bench.DEFAULT_POQUELIN_REF)
        self.assertEqual(args.poquelin_noop_runs, 4)
        self.assertEqual(args.poquelin_edit_runs, 3)
        self.assertEqual(args.poquelin_test_edit_runs, 2)

        wf_path = bench.ROOT / ".github" / "workflows" / "benchmark.yml"
        wf_text = wf_path.read_text(encoding="utf-8")
        self.assertIn("bench-poquelin-linux:", wf_text)
        self.assertIn("poquelin", stage2.DISPATCH_SUITES)
        self.assertIn("- poquelin", wf_text)
        self.assertIn("- bench-poquelin-linux", wf_text)
        self.assertIn("--only poquelin", wf_text)

    def test_summarize_timed_runs_cpu_median_is_median_of_sums(self) -> None:
        # Counterexample where median(utime) + median(stime) != median(utime_i + stime_i):
        # utimes = [1.0, 2.0, 10.0] -> median 2.0
        # stimes = [10.0, 1.0, 2.0] -> median 2.0  (sum of medians = 4.0 -- WRONG)
        # per-run sums = [11.0, 3.0, 12.0] -> median = 11.0 (RIGHT)
        runs = [
            {"returncode": 0, "timed_out": False, "wall_s": 5.0, "utime_s": 1.0, "stime_s": 10.0, "cpu_s": 11.0, "stdout": "", "stderr": ""},
            {"returncode": 0, "timed_out": False, "wall_s": 2.0, "utime_s": 2.0, "stime_s": 1.0, "cpu_s": 3.0, "stdout": "", "stderr": ""},
            {"returncode": 0, "timed_out": False, "wall_s": 6.0, "utime_s": 10.0, "stime_s": 2.0, "cpu_s": 12.0, "stdout": "", "stderr": ""},
        ]
        summary = bench.summarize_timed_runs(runs, check_fallbacks=False)
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["runs_total"], 3)
        self.assertEqual(summary["runs_ok"], 3)
        self.assertEqual(summary["runs_failed"], 0)
        self.assertEqual(summary["wall_median_s"], 5.0)
        self.assertEqual(summary["cpu_samples_s"], [11.0, 3.0, 12.0])
        self.assertEqual(summary["cpu_median_s"], 11.0)

    def test_summarize_timed_runs_excludes_failed_runs_and_whole_build_fallback(self) -> None:
        # 1. Fast crash only: must NOT emit wall/cpu medians.
        crash_only = [
            {"returncode": 101, "timed_out": False, "wall_s": 0.02, "utime_s": 0.01, "stime_s": 0.01, "cpu_s": 0.02, "stdout": "", "stderr": "error: internal compiler error"},
        ]
        s_crash = bench.summarize_timed_runs(crash_only, check_fallbacks=True)
        self.assertEqual(s_crash["status"], "failed")
        self.assertEqual(s_crash["runs_ok"], 0)
        self.assertEqual(s_crash["runs_failed"], 1)
        self.assertIsNone(s_crash["wall_median_s"])
        self.assertIsNone(s_crash["cpu_median_s"])
        self.assertEqual(s_crash["wall_samples_s"], [])
        self.assertEqual(s_crash["cpu_samples_s"], [])
        self.assertIn("internal compiler error", s_crash["error"])

        # 2. Mixed ok + fast crash: crash is strictly excluded from samples/medians and marks scenario failed.
        mixed = [
            {"returncode": 0, "timed_out": False, "wall_s": 1.0, "utime_s": 0.8, "stime_s": 0.2, "cpu_s": 1.0, "stdout": "", "stderr": ""},
            {"returncode": 1, "timed_out": False, "wall_s": 0.01, "utime_s": 0.005, "stime_s": 0.005, "cpu_s": 0.01, "stdout": "", "stderr": "error: link failed"},
            {"returncode": 0, "timed_out": False, "wall_s": 1.4, "utime_s": 1.1, "stime_s": 0.3, "cpu_s": 1.4, "stdout": "", "stderr": ""},
        ]
        s_mixed = bench.summarize_timed_runs(mixed, check_fallbacks=False)
        self.assertEqual(s_mixed["status"], "failed")
        self.assertEqual(s_mixed["runs_ok"], 2)
        self.assertEqual(s_mixed["runs_failed"], 1)
        self.assertEqual(s_mixed["wall_samples_s"], [1.0, 1.4])
        self.assertEqual(s_mixed["wall_median_s"], 1.2)
        self.assertEqual(s_mixed["cpu_samples_s"], [1.0, 1.4])
        self.assertEqual(s_mixed["cpu_median_s"], 1.2)

        # 3. Whole-build LLVM fallback with rc=0 is treated as failed and excluded.
        whole_fb = [
            {
                "returncode": 0,
                "timed_out": False,
                "wall_s": 0.5,
                "utime_s": 0.4,
                "stime_s": 0.1,
                "cpu_s": 0.5,
                "stdout": "",
                "stderr": "forge: warning: plugin mismatch: compiling everything with LLVM\n",
            }
        ]
        s_wfb = bench.summarize_timed_runs(whole_fb, check_fallbacks=True)
        self.assertEqual(s_wfb["status"], "failed")
        self.assertTrue(s_wfb["whole_build_fallback"])
        self.assertIsNone(s_wfb["wall_median_s"])
        self.assertIsNone(s_wfb["cpu_median_s"])

    def test_measure_disk_usage_allocated_blocks_and_hardlink_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1 = root / "c1"
            d2 = root / "c2"
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / "artifact.rlib"
            f1.write_bytes(b"x" * 65536)
            f2 = d2 / "artifact.rlib"
            os.link(f1, f2)
            f3 = d2 / "extra.bin"
            f3.write_bytes(b"y" * 16384)

            u1 = bench.measure_disk_usage(d1)
            u2 = bench.measure_disk_usage(d2)
            u_both = bench.measure_disk_usage([d1, d2])

            self.assertEqual(u1["apparent_bytes"], 65536)
            self.assertEqual(u2["apparent_bytes"], 65536 + 16384)
            self.assertEqual(u_both["apparent_bytes"], 65536 + 65536 + 16384)
            self.assertEqual(u_both["unique_inodes"], 2)
            self.assertEqual(u_both["files"], 3)
            # Hardlinked inode is counted only once in allocated_bytes across [d1, d2].
            self.assertEqual(u_both["allocated_bytes"], u2["allocated_bytes"])
            self.assertLess(u_both["allocated_bytes"], u1["allocated_bytes"] + u2["allocated_bytes"])

            # Verify st_blocks * 512 is used directly even when st_blocks * 512 < st_size (sparse/compressed).
            fake_stat = type(
                "FakeStat",
                (),
                {"st_mode": stat.S_IFREG | 0o644, "st_size": 1_000_000, "st_dev": 1, "st_ino": 42, "st_blocks": 16},
            )()
            with patch.object(Path, "lstat", return_value=fake_stat):
                u_sparse = bench.measure_disk_usage(f1)
            self.assertEqual(u_sparse["apparent_bytes"], 1_000_000)
            self.assertEqual(u_sparse["allocated_bytes"], 16 * 512)

    def test_run_poquelin_suite_end_to_end_isolation_edits_and_second_checkout_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo = self._make_fake_poquelin_repo(root)
            work_dir = root / "work"
            work_dir.mkdir()

            base_plugin = root / "base-plugin.so"
            head_plugin = root / "head-plugin.so"
            base_plugin.write_bytes(b"p")
            head_plugin.write_bytes(b"p")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"1.100.1": base_plugin}, "manifest": {}}
            head = {"forge_bin": root / "forge-head", "plugins": {"1.100.1": head_plugin}, "manifest": {}}

            seen_forge_homes: dict[str, set[str]] = {"cargo": set(), "baseline": set(), "head": set()}
            seen_body_edits: list[str] = []
            seen_iface_edits: list[str] = []
            noop_order: list[str] = []

            def fake_run_timed(cmd, *, cwd=None, env=None, timeout=None, **_kwargs):
                assert cwd is not None and env is not None
                self.assertNotIn("CARGO_INCREMENTAL", env)
                self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
                if "fetch" in cmd:
                    return {
                        "returncode": 0,
                        "timed_out": False,
                        "wall_s": 0.1,
                        "utime_s": 0.05,
                        "stime_s": 0.01,
                        "cpu_s": 0.06,
                        "stdout": "",
                        "stderr": "",
                    }
                exe = Path(cmd[0]).name
                if exe == "forge-base":
                    label = "baseline"
                elif exe == "forge-head":
                    label = "head"
                else:
                    label = "cargo"

                if label == "cargo":
                    self.assertNotIn("FORGE_HOME", env)
                    self.assertNotIn("FORGE_STORE", env)
                else:
                    self.assertIn("FORGE_HOME", env)
                    self.assertEqual(env["FORGE_STORE"], str(Path(env["FORGE_HOME"]) / "store"))
                    self.assertEqual(env.get("FORGE_NATIVE_CACHE"), "1")
                    seen_forge_homes[label].add(env["FORGE_HOME"])
                    Path(env["FORGE_STORE"]).mkdir(parents=True, exist_ok=True)
                    (Path(env["FORGE_STORE"]) / "cached.obj").write_bytes(b"s" * 8192)

                tdir = Path(env["CARGO_TARGET_DIR"])
                (tdir / "debug").mkdir(parents=True, exist_ok=True)
                (tdir / "debug" / "libpoquelin.rlib").write_bytes(b"d" * 16384)

                body_text = (cwd / bench.POQUELIN_BODY_EDIT_REL_PATH).read_text(encoding="utf-8")
                iface_text = (cwd / bench.POQUELIN_IFACE_EDIT_REL_PATH).read_text(encoding="utf-8")
                stderr = ""

                if cwd.name.endswith("-2"):
                    if label != "cargo":
                        self.assertEqual(env.get("FORGE_VERBOSE"), "1")
                    if "[wt-first-edit]" in body_text:
                        wall_val = 4.0 if label == "head" else 2.0
                        if label != "cargo":
                            stderr = "forge:   miss poquelin 2048 1200 stored\n"
                    elif "[wt-second-edit]" in body_text:
                        wall_val = 1.0
                        if label != "cargo":
                            stderr = "forge:   miss poquelin 2048 300 stored\n"
                    else:
                        wall_val = 2.0 if label == "cargo" else 0.5
                        if label == "head":
                            stderr = (
                                "forge:   hit dep_a 4096 100 clone\n"
                                "forge:   hit dep_b 8192 200 hardlink\n"
                                "forge: warning: the Forge backend cannot compile `rquickjs-sys` yet (C glue): using LLVM for that crate\n"
                            )
                        elif label == "baseline":
                            stderr = "forge:   hit dep_a 4096 100 copy\n"
                    return {
                        "returncode": 0, "timed_out": False,
                        "wall_s": wall_val,
                        "utime_s": wall_val * 0.75,
                        "stime_s": wall_val * 0.25,
                        "cpu_s": wall_val,
                        "stdout": "", "stderr": stderr,
                    }

                if "--release" in cmd:
                    rdir = tdir / "release"
                    rdir.mkdir(parents=True, exist_ok=True)
                    for idx, bname in enumerate(bench.POQUELIN_RELEASE_BINARIES):
                        bp = rdir / bname
                        bp.write_bytes(b"\x7fELF" + b"a" * (40000 + idx * 10000))
                        os.chmod(bp, 0o755)
                    return {"returncode": 0, "timed_out": False, "wall_s": 10.0, "utime_s": 20.0, "stime_s": 2.0, "cpu_s": 22.0, "stdout": "", "stderr": ""}

                if "[body-" in body_text:
                    self.assertIn(bench.POQUELIN_IFACE_EDIT_NEEDLE, iface_text)
                    seen_body_edits.append(label)
                elif "+ " in iface_text:
                    self.assertIn(bench.POQUELIN_BODY_EDIT_NEEDLE, body_text)
                    seen_iface_edits.append(label)
                elif "test" not in cmd and (tdir / "debug" / ".cold_done").exists():
                    noop_order.append(label)

                (tdir / "debug" / ".cold_done").write_text("1", encoding="utf-8")
                return {
                    "returncode": 0, "timed_out": False,
                    "wall_s": 1.2 if label == "cargo" else 0.8,
                    "utime_s": 0.9 if label == "cargo" else 0.6,
                    "stime_s": 0.3 if label == "cargo" else 0.2,
                    "cpu_s": 1.2 if label == "cargo" else 0.8,
                    "stdout": "", "stderr": stderr,
                }

            with (
                patch.dict(os.environ, {"CARGO_INCREMENTAL": "0", "CARGO_BUILD_BUILD_DIR": "/poisoned/build-dir"}),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
                patch.object(bench, "stripped_size_bytes", return_value=32000),
                patch.object(bench.subprocess, "run", return_value=bench.subprocess.CompletedProcess([], 0)),
            ):
                res = bench.run_poquelin_suite(
                    work_dir,
                    "1.100.1",
                    baseline,
                    head,
                    poquelin_dir=str(fake_repo),
                    poquelin_ref=bench.DEFAULT_POQUELIN_REF,
                    noop_runs=3,
                    edit_runs=2,
                    test_edit_runs=2,
                )

            self.assertEqual(res["status"], "ok")
            # Isolated FORGE_HOME per Forge variant (distinct directories).
            self.assertEqual(len(seen_forge_homes["baseline"]), 1)
            self.assertEqual(len(seen_forge_homes["head"]), 1)
            self.assertNotEqual(seen_forge_homes["baseline"], seen_forge_homes["head"])
            # Body and iface edits executed separately for all 3 variants x 2 runs.
            self.assertEqual(len(seen_body_edits), 6)
            self.assertEqual(len(seen_iface_edits), 6)
            # Noop rounds interleaved in rotated order across 3 rounds.
            self.assertEqual(
                noop_order[:9],
                ["cargo", "baseline", "head", "baseline", "head", "cargo", "head", "cargo", "baseline"],
            )
            # Second-checkout fallback warning for head was detected!
            self.assertEqual(res["head"]["fallbacks"], 1)
            self.assertIn("second-checkout", res["head"]["forge_fallback_warnings"]["by_scenario"])
            self.assertEqual(res["baseline"]["fallbacks"], 0)
            # Explicit run 1 and run 2 after worktree restore (never hidden behind multi-run median).
            for label in ("cargo", "baseline", "head"):
                e1 = res[label]["scenarios"]["edit-first-after-worktree"]
                e2 = res[label]["scenarios"]["edit-second-after-worktree"]
                self.assertEqual(e1["status"], "ok")
                self.assertEqual(e2["status"], "ok")
                self.assertEqual(e1["runs_total"], 1)
                self.assertEqual(e2["runs_total"], 1)
            self.assertEqual(res["head"]["scenarios"]["edit-first-after-worktree"]["wall_median_s"], 4.0)
            self.assertEqual(res["head"]["scenarios"]["edit-second-after-worktree"]["wall_median_s"], 1.0)
            self.assertEqual(res["head"]["first_vs_second_edit_ratio"], 4.0)
            # Store stats captured from FORGE_VERBOSE=1 on second-checkout.
            sc2_st = res["head"]["scenarios"]["second-checkout"]["store_stats"]
            self.assertEqual(sc2_st["hits"], 2)
            self.assertEqual(sc2_st["hits_clone"], 1)
            self.assertEqual(sc2_st["hits_hardlink"], 1)
            self.assertEqual(sc2_st["hits_copy"], 0)
            self.assertEqual(res["baseline"]["scenarios"]["second-checkout"]["store_stats"]["hits_copy"], 1)
            # Second-checkout disk metrics recorded with allocated_bytes and apparent_bytes.
            sc2_disk = res["head"]["scenarios"]["second-checkout"]["disk"]
            self.assertGreater(sc2_disk["checkout2_target"]["allocated_bytes"], 0)
            self.assertGreater(sc2_disk["checkout2_target"]["apparent_bytes"], 0)
            self.assertIsNotNone(sc2_disk["forge_home"])
            self.assertIsNone(res["cargo"]["scenarios"]["second-checkout"]["disk"]["forge_home"])
            # Checkout 2 directories were cleaned up after second-checkout.
            for label in ("cargo", "baseline", "head"):
                self.assertFalse((work_dir / "suite-poquelin" / f"proj-{label}-2").exists())
                self.assertFalse((work_dir / "suite-poquelin" / f"target-{label}-2").exists())
            # Release binary sizes measured for both binaries.
            for bname in bench.POQUELIN_RELEASE_BINARIES:
                self.assertGreater(res["head"]["release_binaries"][bname]["binary_size_bytes"], 0)
                self.assertEqual(res["head"]["release_binaries"][bname]["stripped_size_bytes"], 32000)

    def test_run_poquelin_suite_reports_error_when_cargo_fetch_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="forge-bench-poquelin-fetch-err-") as tmp:
            root = Path(tmp)
            fake_repo = root / "poquelin"
            (fake_repo / "crates" / "poquelin" / "src").mkdir(parents=True)
            (fake_repo / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
            (fake_repo / bench.POQUELIN_BODY_EDIT_REL_PATH).write_text(
                f"fn f() {{ {bench.POQUELIN_BODY_EDIT_NEEDLE} }}\n", encoding="utf-8"
            )
            (fake_repo / bench.POQUELIN_IFACE_EDIT_REL_PATH).write_text(
                f"{bench.POQUELIN_IFACE_EDIT_NEEDLE}\n", encoding="utf-8"
            )
            fake_plugin = root / "librustc_codegen_forge.so"
            fake_plugin.write_bytes(b"")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"1.100.1": fake_plugin}}
            head = {"forge_bin": root / "forge-head", "plugins": {"1.100.1": fake_plugin}}

            def fail_fetch(cmd, **_kwargs):
                return {
                    "returncode": 1,
                    "timed_out": False,
                    "wall_s": 0.1,
                    "utime_s": 0.01,
                    "stime_s": 0.01,
                    "cpu_s": 0.02,
                    "stdout": "",
                    "stderr": "network unreachable",
                }

            with (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "run_timed", side_effect=fail_fetch),
            ):
                res = bench.run_poquelin_suite(
                    root / "work",
                    "1.100.1",
                    baseline,
                    head,
                    poquelin_dir=str(fake_repo),
                    poquelin_ref=bench.DEFAULT_POQUELIN_REF,
                )

            self.assertEqual(res["status"], "error")
            self.assertIn("returncode=1", res["error"])
            self.assertIn("network unreachable", res["error"])

    def test_poquelin_regressions_merge_and_markdown_rendering(self) -> None:
        def _ok_sc(wall: float, cpu: float, n: int = 1) -> dict:
            return {
                "status": "ok",
                "runs_total": n,
                "runs_ok": n,
                "runs_failed": 0,
                "wall_median_s": wall,
                "wall_min_s": wall,
                "wall_max_s": wall,
                "wall_samples_s": [wall] * n,
                "cpu_median_s": cpu,
                "cpu_min_s": cpu,
                "cpu_max_s": cpu,
                "cpu_samples_s": [cpu] * n,
                "fallbacks": 0,
                "whole_build_fallback": False,
                "fallback_details": {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []},
                "error": None,
            }

        def _make_variant(scale: float, *, fail_body: bool = False, extra_fb: int = 0, web_sz: int = 10_000_000) -> dict:
            scs = {
                "cold-build": _ok_sc(30.0 * scale, 90.0 * scale, 1),
                "noop": _ok_sc(0.5 * scale, 0.5 * scale, 5),
                "edit-build-body": _ok_sc(2.0 * scale, 4.0 * scale, 3),
                "edit-build-iface": _ok_sc(6.0 * scale, 15.0 * scale, 3),
                "first-test-build": _ok_sc(25.0 * scale, 80.0 * scale, 1),
                "edit-test-build": _ok_sc(5.0 * scale, 12.0 * scale, 3),
                "release": _ok_sc(60.0 * scale, 180.0 * scale, 1),
                "second-checkout": {
                    **_ok_sc(3.0 * scale, 4.0 * scale, 1),
                    "disk": {
                        "checkout1_target": {"apparent_bytes": 500_000_000, "allocated_bytes": 500_000_000},
                        "checkout2_target": {"apparent_bytes": 500_000_000, "allocated_bytes": 50_000_000},
                        "forge_home": {"apparent_bytes": 450_000_000, "allocated_bytes": 450_000_000},
                        "combined": {"apparent_bytes": 1_450_000_000, "allocated_bytes": 1_000_000_000},
                    },
                    "store_stats": {
                        "hits": 126,
                        "misses": 1,
                        "stored": 1,
                        "hit_rate_pct": 99.21,
                        "hits_clone": 0,
                        "hits_hardlink": 126,
                        "hits_copy": 0,
                        "hits_other": 0,
                        "hit_bytes_total": 1_600_000_000,
                        "source": "verbose",
                    },
                },
                "edit-first-after-worktree": _ok_sc(4.0 * scale, 8.0 * scale, 1),
                "edit-second-after-worktree": _ok_sc(2.0 * scale, 4.0 * scale, 1),
            }
            if fail_body:
                scs["edit-build-body"] = {
                    "status": "failed",
                    "runs_total": 3,
                    "runs_ok": 0,
                    "runs_failed": 3,
                    "wall_median_s": None,
                    "wall_samples_s": [],
                    "cpu_median_s": None,
                    "cpu_samples_s": [],
                    "fallbacks": 0,
                    "whole_build_fallback": False,
                    "fallback_details": {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []},
                    "error": "error: rustc crashed",
                }
            return {
                "status": "failed" if fail_body else "ok",
                "scenarios": scs,
                "first_vs_second_edit_ratio": 2.0,
                "release_binaries": {
                    "poquelin-web": {"binary_size_bytes": web_sz, "stripped_size_bytes": web_sz // 2},
                    "poquelin-demo": {"binary_size_bytes": 8_000_000, "stripped_size_bytes": 4_000_000},
                },
                "fallbacks": extra_fb,
                "whole_build_fallback": False,
                "fallback_details": {"count": extra_fb, "whole_build_fallback": False, "whole_build_reason": None, "crates": []},
                "forge_fallback_warnings": {
                    "total_unique_crates": extra_fb,
                    "whole_build_fallback": False,
                    "crates": [],
                    "by_scenario": {"second-checkout": {"count": extra_fb}} if extra_fb else {},
                },
                "error": "edit-build-body: error: rustc crashed" if fail_body else None,
            }

        # 1. Clean merged report -> 0 regressions, markdown includes all scenarios, binaries, disk, and fallbacks.
        ok_rep = {
            "schema_version": 1,
            "generated_at": "2026-12-08T00:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": {"baseline": {"label": "v0.1.0", "sha": "aaaaaaaaaa"}, "head": {"label": "HEAD", "sha": "bbbbbbbbbb"}},
            "config": {"max_regression_pct": 5.0},
            "suites": {
                "poquelin": {
                    "status": "ok",
                    "repo_url": bench.POQUELIN_REPO_URL,
                    "ref": bench.DEFAULT_POQUELIN_REF,
                    "toolchain": "1.100.1",
                    "scenarios": list(bench.POQUELIN_SCENARIOS),
                    "cargo": _make_variant(1.5),
                    "baseline": _make_variant(1.0),
                    "head": _make_variant(1.0),
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "poquelin.json"
            p.write_text(json.dumps(ok_rep), encoding="utf-8")
            merged = bench.merge_reports([p], max_regression_pct=5.0)
        self.assertEqual(merged["regressions"], [])
        md = bench.render_markdown(merged)
        self.assertIn("### `poquelin`", md)
        for sc in bench.POQUELIN_SCENARIOS:
            self.assertIn(f"`{sc}`", md)
        self.assertIn("`poquelin-web` size", md)
        self.assertIn("`poquelin-demo` size", md)
        self.assertIn("2nd checkout disk (alloc / apparent)", md)
        self.assertIn("Combined disk c1+c2+store", md)
        self.assertIn("1st / 2nd edit ratio (after worktree)", md)
        self.assertIn("2nd checkout store (hits, clone/link/copy)", md)
        self.assertIn("LLVM fallbacks (all scenarios)", md)

        # Legacy 8-scenario poquelin reports remain 100% backwards-compatible.
        legacy_rep = json.loads(json.dumps(ok_rep))
        for side_k in ("cargo", "baseline", "head"):
            legacy_rep["suites"]["poquelin"][side_k]["scenarios"].pop("edit-first-after-worktree")
            legacy_rep["suites"]["poquelin"][side_k]["scenarios"].pop("edit-second-after-worktree")
            legacy_rep["suites"]["poquelin"][side_k].pop("first_vs_second_edit_ratio")
        legacy_regs, _ = bench.analyze_report_findings(legacy_rep, 5.0)
        self.assertEqual(legacy_regs, [])
        legacy_md = bench.render_markdown(legacy_rep)
        self.assertNotIn("`edit-first-after-worktree`", legacy_md)

        # 2. Failed scenario + fallback increase + binary size regression are flagged properly.
        fail_rep = json.loads(json.dumps(ok_rep))
        fail_rep["suites"]["poquelin"]["head"] = _make_variant(1.0, fail_body=True, extra_fb=1, web_sz=12_000_000)
        fail_rep["suites"]["poquelin"]["status"] = "failed"
        regs, _ = bench.analyze_report_findings(fail_rep, 5.0)
        metrics = {r["metric"] for r in regs}
        self.assertIn("edit-build-body", metrics)
        fail_md = bench.render_markdown(fail_rep)
        self.assertIn("**failed** (0/3 ok)", fail_md)
        self.assertIn("LLVM fallback warnings", fail_md)

        # 3. Passing build with size & fallback regression flags both metrics.
        reg_rep = json.loads(json.dumps(ok_rep))
        reg_rep["suites"]["poquelin"]["head"] = _make_variant(1.0, fail_body=False, extra_fb=2, web_sz=12_000_000)
        regs2, _ = bench.analyze_report_findings(reg_rep, 5.0)
        metrics2 = {r["metric"] for r in regs2}
        self.assertIn("LLVM fallbacks", metrics2)
        self.assertIn("poquelin-web binary size", metrics2)


class ExternalRepoPinningAndVerificationTests(unittest.TestCase):
    def test_all_default_external_repo_refs_are_valid_40_char_hex_shas(self) -> None:
        for attr in (
            "DEFAULT_LARAVEL_REF",
            "DEFAULT_FREYA_REF",
            "DEFAULT_RIPGREP_REF",
            "DEFAULT_TYPST_REF",
            "DEFAULT_POQUELIN_REF",
        ):
            val = getattr(bench, attr)
            self.assertIsInstance(val, str, msg=f"{attr} must be a string")
            self.assertRegex(val, r"^[0-9a-f]{40}$", msg=f"{attr} must be a 40-char lowercase hex SHA")

    def test_laravel_and_freya_ref_cli_defaults_and_overrides(self) -> None:
        ap = bench.build_arg_parser()

        default_args = ap.parse_args([])
        self.assertEqual(default_args.laravel_ref, bench.DEFAULT_LARAVEL_REF)
        self.assertEqual(default_args.freya_ref, bench.DEFAULT_FREYA_REF)

        custom_laravel = "1111111111111111111111111111111111111111"
        custom_freya = "2222222222222222222222222222222222222222"
        override_args = ap.parse_args(["--laravel-ref", custom_laravel, "--freya-ref", custom_freya])
        self.assertEqual(override_args.laravel_ref, custom_laravel)
        self.assertEqual(override_args.freya_ref, custom_freya)

        empty_args = ap.parse_args(["--laravel-ref", "", "--freya-ref", ""])
        self.assertEqual(empty_args.laravel_ref, "")
        self.assertEqual(empty_args.freya_ref, "")

        # Verify main() forwards default and overridden refs to clone_or_use_repo for laravel and freya.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "forge"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bundle = {
                "dir": root,
                "manifest": {"ref": "v0.1.3", "label": "v0.1.3", "git_sha": "abc1234567", "toolchains": ["1.100.1"]},
                "forge_bin": fake_bin,
                "plugins": {"1.100.1": root / "plugin.so"},
            }
            fake_suite_res = {
                "status": "ok",
                "toolchain": "1.100.1",
                "cargo": {"status": "ok", "cold_wall_s": 10.0},
                "baseline": {"status": "ok", "cold_wall_s": 8.0, "fallbacks": 0},
                "head": {"status": "ok", "cold_wall_s": 7.5, "fallbacks": 0},
            }

            def run_main_and_capture(extra_argv: list[str]) -> list[dict]:
                calls: list[dict] = []

                def spy_clone(repo_url, local_dir, dest_dir, **kwargs):
                    calls.append({"repo_url": repo_url, "local_dir": local_dir, **kwargs})
                    return root, None

                with (
                    patch.object(bench, "load_prebuilt_bundle", return_value=fake_bundle),
                    patch.object(bench, "clone_or_use_repo", side_effect=spy_clone),
                    patch.object(bench, "run_cargo_project_suite", return_value=fake_suite_res),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    rc = bench.main(
                        [
                            "--only",
                            "laravel,freya",
                            "--baseline-bin-dir",
                            str(root),
                            "--head-bin-dir",
                            str(root),
                            *extra_argv,
                        ]
                    )
                self.assertEqual(rc, 0)
                return calls

            default_calls = run_main_and_capture([])
            self.assertEqual(len(default_calls), 2)
            self.assertEqual(default_calls[0]["repo_url"], bench.LARAVEL_REPO_URL)
            self.assertEqual(default_calls[0].get("ref"), bench.DEFAULT_LARAVEL_REF)
            self.assertEqual(default_calls[1]["repo_url"], bench.FREYA_REPO_URL)
            self.assertEqual(default_calls[1].get("ref"), bench.DEFAULT_FREYA_REF)
            self.assertTrue(default_calls[1].get("recurse_submodules"))

            override_calls = run_main_and_capture(["--laravel-ref", custom_laravel, "--freya-ref", ""])
            self.assertEqual(len(override_calls), 2)
            self.assertEqual(override_calls[0].get("ref"), custom_laravel)
            self.assertIsNone(override_calls[1].get("ref"))

    def test_clone_or_use_repo_verifies_pinned_sha_fail_closed(self) -> None:
        expected_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        wrong_sha = "ffffffffffffffffffffffffffffffffffffffff"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Matching 40-char SHA (case-insensitive) succeeds and runs rev-parse HEAD.
            seen_ok: list[list[str]] = []

            def fake_ok(cmd, **_kwargs):
                seen_ok.append(list(cmd))
                stdout = f"{expected_sha}\n" if list(cmd) == ["git", "rev-parse", "HEAD"] else ""
                return {"returncode": 0, "timed_out": False, "wall_s": 0.01, "cpu_s": 0.01, "stdout": stdout, "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_ok):
                dst, err = bench.clone_or_use_repo(
                    bench.LARAVEL_REPO_URL, None, root / "ok-upper", ref=expected_sha.upper()
                )
            self.assertIsNone(err)
            self.assertEqual(dst, root / "ok-upper")
            self.assertIn(["git", "fetch", "--depth", "1", "origin", "--", expected_sha.upper()], seen_ok)
            self.assertIn(["git", "rev-parse", "HEAD"], seen_ok)

            # 2. Mismatched HEAD SHA fails closed before initializing submodules.
            seen_mismatch: list[list[str]] = []

            def fake_mismatch(cmd, **_kwargs):
                seen_mismatch.append(list(cmd))
                stdout = f"{wrong_sha}\n" if list(cmd) == ["git", "rev-parse", "HEAD"] else ""
                return {"returncode": 0, "timed_out": False, "wall_s": 0.01, "cpu_s": 0.01, "stdout": stdout, "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_mismatch):
                dst, err = bench.clone_or_use_repo(
                    bench.FREYA_REPO_URL, None, root / "mismatch", ref=expected_sha, recurse_submodules=True
                )
            self.assertIsNone(dst)
            self.assertIsNotNone(err)
            assert err is not None
            self.assertIn(wrong_sha, err)
            self.assertIn(expected_sha, err)
            self.assertIn("does not match pinned ref", err)
            self.assertNotIn(
                ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
                seen_mismatch,
            )

            # 3. Failed git rev-parse HEAD fails closed before initializing submodules.
            seen_rev_err: list[list[str]] = []

            def fake_rev_err(cmd, **_kwargs):
                seen_rev_err.append(list(cmd))
                if list(cmd) == ["git", "rev-parse", "HEAD"]:
                    return {
                        "returncode": 128,
                        "timed_out": False,
                        "wall_s": 0.01,
                        "cpu_s": 0.01,
                        "stdout": "",
                        "stderr": "fatal: ambiguous argument 'HEAD'",
                    }
                return {"returncode": 0, "timed_out": False, "wall_s": 0.01, "cpu_s": 0.01, "stdout": "", "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_rev_err):
                dst, err = bench.clone_or_use_repo(
                    bench.FREYA_REPO_URL, None, root / "rev-err", ref=expected_sha, recurse_submodules=True
                )
            self.assertIsNone(dst)
            self.assertIsNotNone(err)
            assert err is not None
            self.assertIn("git rev-parse HEAD failed", err)
            self.assertNotIn(
                ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
                seen_rev_err,
            )

            # 4. Non-SHA ref (branch/tag) does not require SHA equality verification.
            seen_branch: list[list[str]] = []

            def fake_branch(cmd, **_kwargs):
                seen_branch.append(list(cmd))
                return {"returncode": 0, "timed_out": False, "wall_s": 0.01, "cpu_s": 0.01, "stdout": "", "stderr": ""}

            with patch.object(bench, "run_timed", side_effect=fake_branch):
                dst, err = bench.clone_or_use_repo(
                    bench.LARAVEL_REPO_URL, None, root / "branch-ref", ref="main"
                )
            self.assertIsNone(err)
            self.assertEqual(dst, root / "branch-ref")
            self.assertNotIn(["git", "rev-parse", "HEAD"], seen_branch)


class WorktreeStressAndRssSamplerTests(unittest.TestCase):
    def test_process_tree_sampler_linux_procfs_and_macos_ps_parsing(self) -> None:
        # 1. Synthetic Linux /proc directory covering multi-root trees, comm with spaces/parens,
        # reparented descendants sharing pgid, and unrelated processes.
        with tempfile.TemporaryDirectory(prefix="forge-procfs-") as td:
            proc_root = Path(td)

            def _write_stat(pid: int, comm: str, ppid: int, pgid: int, rss_pages: int) -> None:
                pdir = proc_root / str(pid)
                pdir.mkdir()
                # Fields after (comm): state(0) ppid(1) pgrp(2) ... rss(21)
                fields = ["S", str(ppid), str(pgid)] + ["0"] * 18 + [str(rss_pages), "0"]
                (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n", encoding="utf-8")

            _write_stat(100, "cargo", 1, 100, 1000)
            _write_stat(101, "forge (wrap)", 100, 100, 500)
            _write_stat(102, "rustc", 101, 100, 4000)
            # Reparented grandchild (ppid=1) still in root pgid=100 must be counted!
            _write_stat(103, "rustc", 1, 100, 3000)
            # Second concurrent worktree root
            _write_stat(200, "cargo", 1, 200, 1000)
            _write_stat(201, "rustc", 200, 200, 5000)
            # Unrelated host process must NOT be counted
            _write_stat(999, "rustc", 1, 999, 99999)

            table = bench._snapshot_linux_procfs(proc_root, page_size=4096)
            rss, rustc_cnt, proc_cnt = bench._compute_tree_metrics({100, 200}, table)
            self.assertEqual(rss, (1000 + 500 + 4000 + 3000 + 1000 + 5000) * 4096)
            self.assertEqual(rustc_cnt, 3)
            self.assertEqual(proc_cnt, 6)

        # 2. macOS ps output parsing (including paths containing spaces).
        ps_text = "\n".join(
            [
                "  100     1   100   10240 /opt/dev/.cargo/bin/cargo",
                "  101   100   100   51200 /opt/dev/My Toolchain/bin/rustc",
                "  102     1   100   40960 /opt/dev/.rustup/toolchains/nightly/bin/rustc",
                "  200     1   200   20480 /opt/dev/.forge/bin/forge",
                "  201   200   200   61440 /opt/dev/.rustup/toolchains/nightly/bin/rustc",
                "  888     1   888  999999 /usr/bin/rustc",
            ]
        )
        ps_table = bench._parse_macos_ps_output(ps_text)
        ps_rss, ps_rustc, ps_procs = bench._compute_tree_metrics({100, 200}, ps_table)
        self.assertEqual(ps_rss, (10240 + 51200 + 40960 + 20480 + 61440) * 1024)
        self.assertEqual(ps_rustc, 3)
        self.assertEqual(ps_procs, 5)

        # 3. Live background ProcessTreeSampler + run_parallel_timed on real child processes.
        specs = [
            {
                "cmd": [
                    sys.executable,
                    "-c",
                    "import time; b = bytearray(4 * 1024 * 1024); b[0] = 1; b[-1] = 2; time.sleep(0.2)",
                ],
                "label": f"p-{i}",
            }
            for i in range(2)
        ]
        batch = bench.run_parallel_timed(specs, timeout=30, sample_interval_s=0.05)
        self.assertEqual(len(batch["workers"]), 2)
        self.assertTrue(all(w["returncode"] == 0 for w in batch["workers"]))
        self.assertGreaterEqual(batch["rss"]["rss_samples"], 1)
        self.assertIsNotNone(batch["rss"]["peak_rss_bytes"])
        self.assertGreater(batch["rss"]["peak_rss_bytes"], 0)
        self.assertIn(batch["rss"]["rss_sampler"], ("procfs", "ps"))

    def test_parse_and_merge_forge_store_stats_verbose_and_summary(self) -> None:
        verbose_log = "\n".join(
            [
                "forge:   hit serde 10000 120 clone",
                "forge:   hit regex 25000 340 hardlink",
                "forge:   hit memchr 5000 50 link",
                "forge:   hit syn 40000 800 copy",
                "forge:   miss wt_engine 12000 450 stored",
                "forge:   miss wt_app 8000 200 stored for this checkout only",
                "forge:   miss proc_x 1000 10 output embeds workspace path",
                "forge:   cc-hit foo.c 100 5 hit",
                "forge:   cc-miss bar.c 200 20 miss",
                "forge: 4 units from the store (80 KB copied; 1.3 s of rustc skipped), 3 compiled (2 added to the store)",
            ]
        )
        st = bench.parse_forge_store_stats(verbose_log)
        self.assertEqual(st["source"], "verbose")
        self.assertEqual(st["hits"], 4)
        self.assertEqual(st["misses"], 3)
        self.assertEqual(st["stored"], 2)
        self.assertAlmostEqual(st["hit_rate_pct"], 57.14, places=2)
        self.assertEqual(st["hits_clone"], 1)
        self.assertEqual(st["hits_hardlink"], 2)
        self.assertEqual(st["hits_copy"], 1)
        self.assertEqual(st["hits_other"], 0)
        self.assertEqual(st["hit_bytes_total"], 80000)
        self.assertEqual(st["hit_bytes_clone"], 10000)
        self.assertEqual(st["hit_bytes_hardlink"], 30000)
        self.assertEqual(st["hit_bytes_copy"], 40000)
        self.assertEqual(st["hit_rustc_ms_saved"], 1310)
        self.assertEqual(st["native_hits"], 1)
        self.assertEqual(st["native_misses"], 1)

        # Fallback to summary-line parsing when verbose per-unit lines are absent.
        summary_log = (
            "forge: 126 units from the store (1.59 GB copied; 240.1 s of rustc skipped), "
            "1 compiled (1 added to the store)\n"
        )
        st_sum = bench.parse_forge_store_stats(summary_log)
        self.assertEqual(st_sum["source"], "summary")
        self.assertEqual(st_sum["hits"], 126)
        self.assertEqual(st_sum["misses"], 1)
        self.assertEqual(st_sum["stored"], 1)
        self.assertEqual(st_sum["hits_copy"], 126)
        self.assertEqual(st_sum["hit_bytes_copy"], 1_590_000_000)
        self.assertEqual(st_sum["hit_rustc_ms_saved"], 240100)

        # SI (1000-based, matching forge-tool::store::human) vs IEC (1024-based) byte parsing.
        self.assertEqual(bench._parse_human_bytes("512 kB"), 512_000)
        self.assertEqual(bench._parse_human_bytes("2.5 MB"), 2_500_000)
        self.assertEqual(bench._parse_human_bytes("1.59 GB"), 1_590_000_000)
        self.assertEqual(bench._parse_human_bytes("512 KiB"), 512 * 1024)
        self.assertEqual(bench._parse_human_bytes("2 MiB"), 2 * 1024**2)
        self.assertEqual(bench._parse_human_bytes("1 GiB"), 1024**3)

        merged = bench.merge_forge_store_stats([st, st_sum])
        self.assertEqual(merged["hits"], 130)
        self.assertEqual(merged["misses"], 4)
        self.assertEqual(merged["hits_copy"], 127)
        self.assertEqual(merged["hits_hardlink"], 2)
        self.assertEqual(merged["hits_clone"], 1)
        self.assertEqual(merged["source"], "verbose")

    def test_worktree_stress_config_cli_and_workflow_validation(self) -> None:
        self.assertIn("worktree-stress", bench.ALL_SUITES)
        self.assertEqual(bench.validate_suite_list("worktree-stress"), ["worktree-stress"])
        self.assertIn("worktree-stress", bench.validate_suite_list("all"))
        self.assertEqual(
            bench.WORKTREE_STRESS_SCENARIOS,
            (
                "parallel-4wt-cold",
                "parallel-4wt-divergent-edits",
                "second-checkout",
                "edit-first-after-worktree",
                "edit-second-after-worktree",
            ),
        )
        self.assertEqual(bench.validate_worktree_count(4), 4)
        with self.assertRaises(ValueError):
            bench.validate_worktree_count(1)
        with self.assertRaises(ValueError):
            bench.validate_worktree_count(99)
        self.assertEqual(bench.validate_rss_sample_ms(50), 50.0)
        with self.assertRaises(ValueError):
            bench.validate_rss_sample_ms(1.0)

        ap = bench.build_arg_parser()
        args = ap.parse_args(
            [
                "--only",
                "worktree-stress",
                "--worktree-stress-worktrees",
                "4",
                "--worktree-stress-cargo-args",
                "test -p wt-engine --no-run",
                "--rss-sample-ms",
                "50",
            ]
        )
        self.assertEqual(bench.validate_suite_list(args.suites), ["worktree-stress"])
        self.assertEqual(args.worktree_stress_worktrees, 4)
        self.assertEqual(args.worktree_stress_cargo_args, "test -p wt-engine --no-run")
        self.assertEqual(args.rss_sample_ms, 50.0)

        wf_text = (bench.ROOT / ".github" / "workflows" / "benchmark.yml").read_text(encoding="utf-8")
        self.assertIn("bench-worktree-stress-linux:", wf_text)
        self.assertIn("- worktree-stress", wf_text)
        self.assertIn("worktree-stress", stage2.DISPATCH_SUITES)
        self.assertIn("- bench-worktree-stress-linux", wf_text)
        self.assertIn("--only worktree-stress", wf_text)

    def test_run_worktree_stress_suite_end_to_end_parallel_worktrees_and_first_edit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="forge-wt-stress-test-") as td:
            root = Path(td)
            work_dir = root / "work"
            work_dir.mkdir()

            base_plugin = root / "base-plugin.so"
            head_plugin = root / "head-plugin.so"
            base_plugin.write_bytes(b"p")
            head_plugin.write_bytes(b"p")
            baseline = {"forge_bin": root / "forge-base", "plugins": {"nightly-2026-11-13": base_plugin}, "manifest": {}}
            head = {"forge_bin": root / "forge-head", "plugins": {"nightly-2026-11-13": head_plugin}, "manifest": {}}

            seen_forge_homes: dict[str, set[str]] = {"cargo": set(), "baseline": set(), "head": set()}
            seen_divergent_edits: dict[str, set[str]] = {"cargo": set(), "baseline": set(), "head": set()}
            seen_wt_git_files: list[bool] = []
            call_lock = threading.Lock()

            def fake_run_timed(cmd, *, cwd=None, env=None, timeout=None, on_spawn=None, **_kwargs):
                assert cwd is not None and env is not None
                self.assertNotIn("CARGO_INCREMENTAL", env)
                self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
                if "fetch" in cmd:
                    (cwd / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
                    return {"returncode": 0, "timed_out": False, "wall_s": 0.05, "utime_s": 0.02, "stime_s": 0.01, "cpu_s": 0.03, "stdout": "", "stderr": ""}

                if on_spawn is not None:
                    on_spawn(os.getpid())

                exe = Path(cmd[0]).name
                label = "baseline" if exe == "forge-base" else ("head" if exe == "forge-head" else "cargo")
                # Verify real detached git worktree (.git is a file, not a directory).
                with call_lock:
                    seen_wt_git_files.append((cwd / ".git").is_file())

                tdir = Path(env["CARGO_TARGET_DIR"])
                (tdir / "debug").mkdir(parents=True, exist_ok=True)
                art = tdir / "debug" / "libwt_engine.rlib"

                if label == "cargo":
                    self.assertNotIn("FORGE_HOME", env)
                    self.assertNotIn("FORGE_VERBOSE", env)
                    art.write_bytes(b"c" * 32768)
                else:
                    self.assertEqual(env.get("FORGE_VERBOSE"), "1")
                    self.assertEqual(env.get("FORGE_NATIVE_CACHE"), "1")
                    fstore = Path(env["FORGE_STORE"])
                    fstore.mkdir(parents=True, exist_ok=True)
                    blob = fstore / "shared_dep.rlib"
                    with call_lock:
                        seen_forge_homes[label].add(env["FORGE_HOME"])
                        if not blob.exists():
                            blob.write_bytes(b"s" * 65536)
                    if not art.exists():
                        # Head hardlinks from store; baseline copies to test measure_disk_usage dedup!
                        if label == "head":
                            os.link(blob, art)
                        else:
                            shutil.copy2(blob, art)

                edit_text = (cwd / bench.WORKTREE_STRESS_EDIT_REL_PATH).read_text(encoding="utf-8")
                stderr = ""
                wall_s = 0.5
                if "wt-engine-body-div-" in edit_text:
                    with call_lock:
                        seen_divergent_edits[label].add(edit_text)
                    wall_s = 0.8 if label == "cargo" else (1.2 if label == "baseline" else 0.6)
                    if label != "cargo":
                        stderr = "forge:   hit wt_core 32768 200 hardlink\nforge:   miss wt_engine 16384 500 stored\n"
                elif "wt-engine-body-wt-first-" in edit_text:
                    wall_s = 1.0 if label == "cargo" else (4.0 if label == "baseline" else 1.1)
                    if label != "cargo":
                        stderr = "forge:   miss wt_engine 16384 900 stored\n"
                elif "wt-engine-body-wt-second-" in edit_text:
                    wall_s = 1.0
                    if label != "cargo":
                        stderr = "forge:   miss wt_engine 16384 300 stored\n"
                elif cwd.name.endswith("-fresh"):
                    wall_s = 2.0 if label == "cargo" else (0.9 if label == "baseline" else 0.3)
                    if label == "head":
                        stderr = "forge:   hit wt_core 65536 400 hardlink\nforge:   hit wt_engine 32768 600 hardlink\n"
                    elif label == "baseline":
                        stderr = "forge:   hit wt_core 65536 400 copy\nforge:   hit wt_engine 32768 600 copy\n"
                else:
                    # parallel-4wt-cold
                    wall_s = 2.5 if label == "cargo" else (1.8 if label == "baseline" else 1.0)
                    if label == "head":
                        stderr = "forge:   hit serde 65536 300 hardlink\nforge:   miss wt_engine 16384 400 stored\n"
                    elif label == "baseline":
                        stderr = "forge:   miss serde 65536 300 stored\nforge:   miss wt_engine 16384 400 stored\n"

                return {
                    "returncode": 0,
                    "timed_out": False,
                    "wall_s": wall_s,
                    "utime_s": wall_s * 0.8,
                    "stime_s": wall_s * 0.2,
                    "cpu_s": wall_s,
                    "stdout": "",
                    "stderr": stderr,
                }

            with (
                patch.dict(os.environ, {"CARGO_INCREMENTAL": "0", "CARGO_BUILD_BUILD_DIR": "/poisoned/build-dir"}),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "run_timed", side_effect=fake_run_timed),
            ):
                res = bench.run_worktree_stress_suite(
                    work_dir,
                    "nightly-2026-11-13",
                    baseline,
                    head,
                    worktree_count=4,
                    sample_interval_s=0.05,
                )

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["fixture"], "builtin-3crate")
            self.assertEqual(res["config"]["worktree_count"], 4)
            # Every single build ran inside a genuine detached git worktree.
            self.assertTrue(seen_wt_git_files)
            self.assertTrue(all(seen_wt_git_files))
            # Isolated FORGE_HOME per Forge variant.
            self.assertEqual(len(seen_forge_homes["baseline"]), 1)
            self.assertEqual(len(seen_forge_homes["head"]), 1)
            self.assertNotEqual(seen_forge_homes["baseline"], seen_forge_homes["head"])
            # All 4 worktrees received 4 distinct 1-line edits in parallel-4wt-divergent-edits.
            for label in ("cargo", "baseline", "head"):
                self.assertEqual(len(seen_divergent_edits[label]), 4)
                self.assertEqual(res[label]["scenarios"]["parallel-4wt-cold"]["parallel_workers"], 4)
                self.assertEqual(res[label]["scenarios"]["parallel-4wt-divergent-edits"]["parallel_workers"], 4)
                self.assertEqual(res[label]["scenarios"]["edit-first-after-worktree"]["runs_total"], 1)
                self.assertEqual(res[label]["scenarios"]["edit-second-after-worktree"]["runs_total"], 1)
            # Store breakdown aggregated across 4 concurrent workers.
            head_cold_st = res["head"]["scenarios"]["parallel-4wt-cold"]["store_stats"]
            self.assertEqual(head_cold_st["hits"], 4)
            self.assertEqual(head_cold_st["hits_hardlink"], 4)
            self.assertEqual(head_cold_st["misses"], 4)
            # Warm second-checkout must hit the store with zero misses (no CARGO_BUILD_BUILD_DIR poisoning).
            for label in ("baseline", "head"):
                sc2_st = res[label]["scenarios"]["second-checkout"]["store_stats"]
                self.assertGreater(sc2_st["hits"], 0)
                self.assertEqual(sc2_st["misses"], 0)
            # Hardlinked head uses strictly less combined allocated disk across 4 worktrees + store than copying baseline.
            head_alloc = res["head"]["scenarios"]["parallel-4wt-cold"]["disk"]["combined"]["allocated_bytes"]
            base_alloc = res["baseline"]["scenarios"]["parallel-4wt-cold"]["disk"]["combined"]["allocated_bytes"]
            self.assertLess(head_alloc, base_alloc)
            # Temporary worktrees, targets, and forge homes were cleaned up after each variant.
            suite_work = work_dir / "suite-worktree-stress"
            for label in ("cargo", "baseline", "head"):
                self.assertFalse((suite_work / f"forge-home-{label}").exists())
                self.assertFalse((suite_work / f"wt-{label}-fresh").exists())
                self.assertFalse((suite_work / f"target-{label}-wt1").exists())

    def test_worktree_stress_regressions_merge_and_markdown_rendering(self) -> None:
        def _ok_wts_sc(
            wall: float,
            rss: int,
            rustc_n: int,
            *,
            workers: int = 1,
            alloc_bytes: int | None = None,
            store_stats: dict | None = None,
        ) -> dict:
            disk = (
                {"combined": {"allocated_bytes": alloc_bytes, "apparent_bytes": alloc_bytes * 2}}
                if alloc_bytes is not None
                else None
            )
            return {
                "status": "ok",
                "parallel_workers": workers,
                "runs_total": workers,
                "runs_ok": workers,
                "runs_failed": 0,
                "wall_s": wall,
                "wall_median_s": wall,
                "worker_wall_s": [wall] * workers,
                "cpu_s": wall * workers,
                "cpu_median_s": wall * workers,
                "worker_cpu_s": [wall] * workers,
                "peak_rss_bytes": rss,
                "peak_concurrent_rustc": rustc_n,
                "peak_concurrent_procs": rustc_n + workers,
                "rss_samples": 20,
                "rss_sampler": "procfs",
                "disk": disk,
                "store_stats": store_stats,
                "fallbacks": 0,
                "whole_build_fallback": False,
                "fallback_details": {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []},
                "error": None,
            }

        def _make_variant(
            *,
            scale: float = 1.0,
            e1_wall: float = 1.5,
            e2_wall: float = 1.2,
            div_rss: int = 800_000_000,
            cold_disk: int = 500_000_000,
            is_forge: bool = True,
            extra_fb: int = 0,
        ) -> dict:
            st_cold = (
                {
                    "hits": 60,
                    "misses": 20,
                    "stored": 20,
                    "hit_rate_pct": 75.0,
                    "hits_clone": 0,
                    "hits_hardlink": 60,
                    "hits_copy": 0,
                    "hits_other": 0,
                    "hit_bytes_total": 120_000_000,
                    "source": "verbose",
                }
                if is_forge
                else None
            )
            scs = {
                "parallel-4wt-cold": _ok_wts_sc(12.0 * scale, 900_000_000, 8, workers=4, alloc_bytes=cold_disk, store_stats=st_cold),
                "parallel-4wt-divergent-edits": _ok_wts_sc(6.0 * scale, div_rss, 4, workers=4, alloc_bytes=cold_disk + 20_000_000),
                "second-checkout": _ok_wts_sc(1.5 * scale, 200_000_000, 1, workers=1, alloc_bytes=cold_disk // 2, store_stats=st_cold),
                "edit-first-after-worktree": _ok_wts_sc(e1_wall, 300_000_000, 1, workers=1),
                "edit-second-after-worktree": _ok_wts_sc(e2_wall, 250_000_000, 1, workers=1),
            }
            return {
                "status": "ok",
                "scenarios": scs,
                "first_vs_second_edit_ratio": round(e1_wall / e2_wall, 3),
                "fallbacks": extra_fb,
                "whole_build_fallback": False,
                "fallback_details": {"count": extra_fb, "whole_build_fallback": False, "whole_build_reason": None, "crates": []},
                "forge_fallback_warnings": {
                    "total_unique_crates": extra_fb,
                    "whole_build_fallback": False,
                    "crates": [],
                    "by_scenario": {"parallel-4wt-cold": {"count": extra_fb}} if extra_fb else {},
                },
                "error": None,
            }

        ok_rep = {
            "schema_version": 1,
            "generated_at": "2026-12-08T00:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": {"baseline": {"label": "v0.1.8", "sha": "aaaaaaaaaa"}, "head": {"label": "HEAD", "sha": "bbbbbbbbbb"}},
            "config": {"max_regression_pct": 5.0},
            "suites": {
                "worktree-stress": {
                    "status": "ok",
                    "fixture": "builtin-3crate",
                    "toolchain": "nightly-2026-11-13",
                    "scenarios": list(bench.WORKTREE_STRESS_SCENARIOS),
                    "config": {"worktree_count": 4, "cargo_args": ["build", "--workspace"]},
                    "cargo": _make_variant(scale=1.8, e1_wall=2.0, e2_wall=1.5, is_forge=False),
                    "baseline": _make_variant(scale=1.0),
                    "head": _make_variant(scale=1.0),
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wts.json"
            p.write_text(json.dumps(ok_rep), encoding="utf-8")
            merged = bench.merge_reports([p], max_regression_pct=5.0)
        self.assertEqual(merged["regressions"], [])
        md = bench.render_markdown(merged)
        self.assertIn("### `worktree-stress`", md)
        self.assertIn("`parallel-4wt-cold`", md)
        self.assertIn("`parallel-4wt-divergent-edits`", md)
        self.assertIn("`edit-first-after-worktree` (run 1)", md)
        self.assertIn("`edit-second-after-worktree` (run 2)", md)
        self.assertIn("1st / 2nd edit ratio (after worktree)", md)
        self.assertIn("4-wt cold combined disk (alloc / app)", md)
        self.assertIn("Store Restore Breakdown (`FORGE_VERBOSE=1`)", md)

        # Regressions: first-edit spike + parallel RSS spike + combined disk spike + fallback increase.
        reg_rep = json.loads(json.dumps(ok_rep))
        reg_rep["suites"]["worktree-stress"]["head"] = _make_variant(
            scale=1.0,
            e1_wall=4.5,
            e2_wall=1.2,
            div_rss=1_100_000_000,
            cold_disk=700_000_000,
            extra_fb=1,
        )
        regs, _ = bench.analyze_report_findings(reg_rep, 5.0)
        metrics = {r["metric"] for r in regs}
        self.assertIn("edit-first-after-worktree (wall)", metrics)
        self.assertIn("parallel-4wt-divergent-edits (peak RSS)", metrics)
        self.assertIn("parallel-4wt-cold (combined disk)", metrics)
        self.assertIn("LLVM fallbacks", metrics)

        # Small RSS jitter below 16 MiB floor must NOT false-positive.
        jitter_rep = json.loads(json.dumps(ok_rep))
        jitter_rep["suites"]["worktree-stress"]["baseline"]["scenarios"]["parallel-4wt-divergent-edits"]["peak_rss_bytes"] = 50_000_000
        jitter_rep["suites"]["worktree-stress"]["head"]["scenarios"]["parallel-4wt-divergent-edits"]["peak_rss_bytes"] = 58_000_000
        jitter_regs, _ = bench.analyze_report_findings(jitter_rep, 5.0)
        self.assertEqual(jitter_regs, [])

        # Moderate single-sample wall (+10%) and RSS (+10%) jitter must route to noisy_deltas, not regressions.
        noisy_rep = json.loads(json.dumps(ok_rep))
        noisy_rep["suites"]["worktree-stress"]["head"]["scenarios"]["edit-first-after-worktree"]["wall_s"] = 1.65
        noisy_rep["suites"]["worktree-stress"]["head"]["scenarios"]["edit-first-after-worktree"]["wall_median_s"] = 1.65
        noisy_rep["suites"]["worktree-stress"]["head"]["scenarios"]["parallel-4wt-divergent-edits"]["peak_rss_bytes"] = 880_000_000
        noisy_regs, noisy_info = bench.analyze_report_findings(noisy_rep, 5.0)
        self.assertEqual(noisy_regs, [])
        noisy_metrics = {n["metric"] for n in noisy_info}
        self.assertIn("edit-first-after-worktree (wall)", noisy_metrics)
        self.assertIn("parallel-4wt-divergent-edits (peak RSS)", noisy_metrics)


class KernelsSuiteTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.2.0", "ref": "v0.2.0", "sha": "aaaaaaaaaa111111", "tag": "v0.2.0"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "bbbbbbbbbb222222", "tag": None},
        }

    def test_kernels_crate_exists_and_suite_registered_in_core(self) -> None:
        repo_root = BENCH_PATH.parent.parent
        kdir = repo_root / "bench" / "kernels"
        self.assertTrue((kdir / "Cargo.toml").is_file())
        self.assertTrue((kdir / "Cargo.lock").is_file())
        self.assertTrue((kdir / "src" / "main.rs").is_file())
        main_rs = (kdir / "src" / "main.rs").read_text(encoding="utf-8")
        self.assertEqual(len(bench.KERNELS_EXPECTED_NAMES), 20)
        for name in bench.KERNELS_EXPECTED_NAMES:
            self.assertIn(f'"{name}"', main_rs)
        self.assertIn("kernels", bench.ALL_SUITES)
        self.assertIn("kernels", bench.FAST_SUITES)
        self.assertIn("kernels", bench.validate_suite_list("core"))
        self.assertEqual(bench.validate_suite_list("kernels"), ["kernels"])

    def test_parse_kernels_output_valid_and_malformed(self) -> None:
        ck, tm = bench.parse_kernels_output(
            "sha256\t4348114da8c9cc10\nmemchr\te747ef93cee4b2b0\n",
            "sha256\t1000\t110000000\t115000000\nmemchr\t30000\t17000000\t17500000\n",
        )
        self.assertEqual(ck, {"sha256": "4348114da8c9cc10", "memchr": "e747ef93cee4b2b0"})
        self.assertEqual(tm["sha256"], {"iters": 1000, "min_ns": 110_000_000, "med_ns": 115_000_000})
        self.assertEqual(tm["memchr"], {"iters": 30000, "min_ns": 17_000_000, "med_ns": 17_500_000})
        with self.assertRaises(ValueError):
            bench.parse_kernels_output("bad_line_without_tab\n", "")
        with self.assertRaises(ValueError):
            bench.parse_kernels_output("sha256\tabcd\n", "sha256\t1000\tonly_three\n")

    def test_run_kernels_suite_interleaved_geomean_checksum_and_fallback_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kdir = root / "bench" / "kernels"
            (kdir / "src").mkdir(parents=True)
            (kdir / "Cargo.toml").write_text('[package]\nname = "kernels"\nversion = "0.0.0"\n', encoding="utf-8")
            (kdir / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
            (kdir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            fake_plugin = root / bench.plugin_filename()
            fake_plugin.write_bytes(b"so")
            bundle = {"forge_bin": root / "forge", "plugins": {"nightly-2026-11-13": fake_plugin}}

            run_order: list[str] = []

            def _make_outputs(variant: str, *, mismatch_head: bool = False) -> tuple[str, str]:
                out_lines: list[str] = []
                err_lines: list[str] = []
                for idx, kname in enumerate(bench.KERNELS_EXPECTED_NAMES):
                    ck = f"{idx + 1:016x}"
                    if mismatch_head and variant == "head" and kname == "sha256":
                        ck = "deadbeefcafebabe"
                    out_lines.append(f"{kname}\t{ck}")
                    # Make half the kernels faster than LLVM (<1.0x) on head.
                    base_ns = 50_000_000
                    if variant == "cargo":
                        med_ns = base_ns
                    elif variant == "baseline":
                        med_ns = int(base_ns * (0.95 if idx < 10 else 1.02))
                    else:
                        med_ns = int(base_ns * (0.90 if idx < 12 else 1.01))
                    err_lines.append(f"{kname}\t1000\t{med_ns - 100000}\t{med_ns}")
                return "\n".join(out_lines) + "\n", "\n".join(err_lines) + "\n"

            def _run_case(*, mismatch_head: bool = False, head_fallback: bool = False) -> dict:
                run_order.clear()

                def fake_run_timed(cmd, **kwargs):
                    cwd = kwargs.get("cwd")
                    if cwd is not None and "build" in cmd:
                        tdir = Path(kwargs["env"]["CARGO_TARGET_DIR"])
                        exe = tdir / "release" / "kernels"
                        exe.parent.mkdir(parents=True, exist_ok=True)
                        exe.write_bytes(b"ELF")
                        os.chmod(exe, 0o755)
                        stderr = ""
                        if head_fallback and tdir.name == "target-head":
                            stderr = "forge: warning: the Forge backend cannot compile `sha2` yet (test): using LLVM for that crate\n"
                        return {"returncode": 0, "timed_out": False, "wall_s": 2.0, "cpu_s": 4.0, "stdout": "", "stderr": stderr}
                    variant = Path(cmd[0]).parent.parent.name.replace("target-", "")
                    run_order.append(variant)
                    so, se = _make_outputs(variant, mismatch_head=mismatch_head)
                    return {"returncode": 0, "timed_out": False, "wall_s": 1.0, "cpu_s": 1.0, "stdout": so, "stderr": se}

                with (
                    patch.object(bench, "ensure_toolchain_installed", return_value=True),
                    patch.object(bench.subprocess, "run"),
                    patch.object(bench, "stripped_size_bytes", return_value=500_000),
                    patch.object(bench, "run_timed", side_effect=fake_run_timed),
                ):
                    return bench.run_kernels_suite(
                        root,
                        root / "work",
                        "nightly-2026-11-13",
                        bundle,
                        bundle,
                        runtime_runs=3,
                    )

            # 1. Clean 20/20 run: rotating interleaved order, 0 fallbacks, identical checksums, geomean & <1.000x.
            res_ok = _run_case()
            self.assertEqual(res_ok["status"], "ok")
            self.assertEqual(res_ok["kernel_count"], 20)
            self.assertEqual(res_ok["checksum_identical_count"], 20)
            self.assertTrue(res_ok["all_checksums_identical"])
            self.assertEqual(res_ok["lt_1x_llvm_head"], 12)
            self.assertEqual(res_ok["lt_1x_llvm_baseline"], 10)
            self.assertLess(res_ok["geomean_head_over_cargo"], 1.0)
            self.assertEqual(
                run_order,
                ["cargo", "baseline", "head", "baseline", "head", "cargo", "head", "cargo", "baseline"],
            )
            rep_ok = {
                "schema_version": 1,
                "generated_at": "2026-12-12T00:00:00Z",
                "host": {"target": "x86_64-unknown-linux-gnu"},
                "refs": self._base_refs(),
                "config": {"max_regression_pct": 5.0},
                "suites": {"kernels": res_ok},
            }
            regs_ok, _ = bench.analyze_report_findings(rep_ok, 5.0)
            self.assertEqual(regs_ok, [])
            md = bench.render_markdown(rep_ok)
            self.assertIn("### Kernels (`bench/kernels`", md)
            self.assertIn("20/20 identical", md)
            self.assertIn("12/20", md)
            self.assertIn("**Geomean**", md)

            # 2. Checksum mismatch on head -> hard failure!
            res_ck = _run_case(mismatch_head=True)
            self.assertEqual(res_ck["status"], "checksum_mismatch")
            self.assertFalse(res_ck["all_checksums_identical"])
            self.assertEqual(res_ck["checksum_identical_count"], 19)
            regs_ck, _ = bench.analyze_report_findings(
                {"host": {"target": "x86_64-unknown-linux-gnu"}, "suites": {"kernels": res_ck}},
                5.0,
            )
            self.assertTrue(
                any(r["suite"] == "kernels" and r["metric"] == "sha256 checksum" and r["severity"] == "failure" for r in regs_ck),
                f"expected hard checksum failure, got {regs_ck}",
            )

            # 3. Any LLVM fallback on head (even if baseline also had 1!) -> hard failure!
            res_fb = _run_case(head_fallback=True)
            self.assertEqual(res_fb["status"], "failed")
            self.assertEqual(res_fb["build"]["head"]["fallbacks"], 1)
            res_fb["build"]["baseline"]["fallbacks"] = 1
            regs_fb, _ = bench.analyze_report_findings(
                {"host": {"target": "x86_64-unknown-linux-gnu"}, "suites": {"kernels": res_fb}},
                5.0,
            )
            self.assertTrue(
                any(r["suite"] == "kernels" and r["metric"] == "LLVM fallbacks" and r["severity"] == "failure" for r in regs_fb),
                f"expected hard LLVM fallback failure, got {regs_fb}",
            )


class RustAppsAndBunRemovalTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.2.0", "ref": "v0.2.0", "sha": "aaaaaaaaaa111111", "tag": "v0.2.0"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "bbbbbbbbbb222222", "tag": None},
        }

    def test_bun_removed_from_cli_suites_and_workflow(self) -> None:
        self.assertNotIn("bun", bench.ALL_SUITES)
        self.assertFalse(hasattr(bench, "run_bun_suite"))
        self.assertFalse(hasattr(bench, "DEFAULT_BUN_REF"))
        ap = bench.build_arg_parser()
        opt_strings = {s for a in ap._actions for s in a.option_strings}
        self.assertNotIn("--bun-dir", opt_strings)
        self.assertNotIn("--bun-ref", opt_strings)
        self.assertIn("--ripgrep-dir", opt_strings)
        self.assertIn("--ripgrep-ref", opt_strings)
        self.assertIn("--typst-dir", opt_strings)
        self.assertIn("--typst-ref", opt_strings)

        wf_path = BENCH_PATH.parent.parent / ".github" / "workflows" / "benchmark.yml"
        wf_text = wf_path.read_text(encoding="utf-8")
        self.assertNotIn("bench-bun", wf_text)
        self.assertNotIn("oven-sh/bun", wf_text)
        self.assertIn("bench-rust-apps-linux:", wf_text)
        self.assertIn("--only rust-apps", wf_text)
        self.assertIn("--only programs,kernels,synbench,realworld", wf_text)
        self.assertIn("cp -R bench/kernels harness/bench/kernels", wf_text)
        self.assertIn("--cap-drop ALL", wf_text)
        self.assertIn("--security-opt no-new-privileges:true", wf_text)

    def test_ripgrep_and_typst_fixtures_cli_wiring_merge_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rg_dir = bench.prepare_ripgrep_fixture(root)
            shards = sorted(rg_dir.glob("shard_*.txt"))
            self.assertEqual(len(shards), 16)
            self.assertIn("tag=forge_", shards[0].read_text(encoding="utf-8"))

            tp_doc = bench.prepare_typst_fixture(root)
            self.assertTrue(tp_doc.is_file())
            tp_src = tp_doc.read_text(encoding="utf-8")
            self.assertIn("#set page(height: auto", tp_src)

            # Verify main() forwards pinned refs & stable toolchain 1.101.0 for rust-apps.
            fake_bin = root / "forge"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bundle = {
                "dir": root,
                "manifest": {"ref": "v0.2.0", "label": "v0.2.0", "git_sha": "abc1234567", "toolchains": ["1.101.0"]},
                "forge_bin": fake_bin,
                "plugins": {"1.101.0": root / "plugin.so"},
            }
            clone_calls: list[dict] = []
            cargo_calls: list[dict] = []

            def spy_clone(repo_url, local_dir, dest_dir, **kwargs):
                clone_calls.append({"repo_url": repo_url, "ref": kwargs.get("ref")})
                return root, None

            def spy_cargo(suite_name, src_dir, work_dir, toolchain, *args, **kwargs):
                cargo_calls.append(
                    {
                        "suite_name": suite_name,
                        "toolchain": toolchain,
                        "binary_name": kwargs.get("binary_name"),
                        "run_binary": kwargs.get("run_binary"),
                        "run_args": kwargs.get("run_args"),
                    }
                )
                return {
                    "status": "ok",
                    "toolchain": toolchain,
                    "identical_stdout": True,
                    "cargo": {"status": "ok", "cold_wall_s": 20.0, "warm_wall_s": 1.0, "noop_wall_s": 0.1, "binary_size_bytes": 5_000_000, "stripped_size_bytes": 4_000_000, "runtime_median_s": 0.10, "output_matches_cargo": True, "fallbacks": 0},
                    "baseline": {"status": "ok", "cold_wall_s": 12.0, "warm_wall_s": 0.6, "noop_wall_s": 0.05, "binary_size_bytes": 4_800_000, "stripped_size_bytes": 3_800_000, "runtime_median_s": 0.09, "output_matches_cargo": True, "fallbacks": 0},
                    "head": {"status": "ok", "cold_wall_s": 11.5, "warm_wall_s": 0.58, "noop_wall_s": 0.04, "binary_size_bytes": 4_750_000, "stripped_size_bytes": 3_750_000, "runtime_median_s": 0.088, "output_matches_cargo": True, "fallbacks": 0},
                }

            out_json = root / "rust-apps.json"
            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=fake_bundle),
                patch.object(bench, "clone_or_use_repo", side_effect=spy_clone),
                patch.object(bench, "run_cargo_project_suite", side_effect=spy_cargo),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = bench.main(
                    [
                        "--only",
                        "rust-apps",
                        "--baseline-bin-dir",
                        str(root),
                        "--head-bin-dir",
                        str(root),
                        "--json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                clone_calls,
                [
                    {"repo_url": bench.RIPGREP_REPO_URL, "ref": bench.DEFAULT_RIPGREP_REF},
                    {"repo_url": bench.TYPST_REPO_URL, "ref": bench.DEFAULT_TYPST_REF},
                ],
            )
            self.assertEqual([c["suite_name"] for c in cargo_calls], ["ripgrep", "typst"])
            self.assertEqual([c["toolchain"] for c in cargo_calls], ["1.101.0", "1.101.0"])
            self.assertEqual([c["binary_name"] for c in cargo_calls], ["rg", "typst"])
            self.assertTrue(all(c["run_binary"] for c in cargo_calls))
            self.assertIn("--format", cargo_calls[1]["run_args"])
            self.assertIn("svg", cargo_calls[1]["run_args"])
            self.assertIn("--creation-timestamp", cargo_calls[1]["run_args"])

            merged = bench.merge_reports([out_json], max_regression_pct=5.0)
            md = bench.render_markdown(merged)
            self.assertIn("### `ripgrep`", md)
            self.assertIn("### `typst`", md)
            self.assertEqual(merged["regressions"], [])

            # Output parity mismatch on head must fail!
            bad_rep = json.loads(out_json.read_text(encoding="utf-8"))
            bad_rep["suites"]["typst"]["identical_stdout"] = False
            bad_rep["suites"]["typst"]["head"]["output_matches_cargo"] = False
            regs_bad, _ = bench.analyze_report_findings(bad_rep, 5.0)
            self.assertTrue(
                any(r["suite"] == "typst" and r["metric"] == "stdout parity" and r["severity"] == "failure" for r in regs_bad),
                f"expected stdout parity failure, got {regs_bad}",
            )


class ShopifyTightenedGatesTests(unittest.TestCase):
    def _base_refs(self) -> dict:
        return {
            "baseline": {"label": "v0.2.0", "ref": "v0.2.0", "sha": "aaaaaaaaaa111111", "tag": "v0.2.0"},
            "head": {"label": "HEAD", "ref": "HEAD", "sha": "bbbbbbbbbb222222", "tag": None},
        }

    def test_shopify_strict_2pct_deterministic_gates_on_all_five_metrics(self) -> None:
        # +3.0% is BELOW the 5.0% noisy timing threshold, but MUST be caught by the strict 2.0%
        # deterministic threshold on wasm_size_bytes, static_instrs, exec_3, exec_50, and exec_200,
        # while a +3.0% clean/incr timing delta must NOT be flagged!
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-12T00:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "max_ir_regression_pct": 2.0},
            "suites": {
                "shopify": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "target": "wasm32-wasip1",
                    "runner": "python-wasmtime",
                    "size_limit_bytes": bench.SHOPIFY_SIZE_LIMIT,
                    "instr_limit": bench.SHOPIFY_INSTR_LIMIT,
                    "profiles": [
                        {
                            "profile": "O3+LTO",
                            "status": "ok",
                            "identical_json": True,
                            "json_mismatches": [],
                            "cargo": {
                                "status": "ok",
                                "wasm_size_bytes": 100_000,
                                "gzip_size_bytes": 40_000,
                                "code_bytes": 80_000,
                                "static_instrs": 10_000,
                                "locals": 400,
                                "exec_3": 40_000,
                                "exec_50": 500_000,
                                "exec_200": 2_000_000,
                                "clean_wall_s": 3.0,
                                "incr_wall_s": 0.5,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "baseline": {
                                "status": "ok",
                                "wasm_size_bytes": 100_000,
                                "gzip_size_bytes": 41_000,
                                "code_bytes": 80_000,
                                "static_instrs": 10_000,
                                "locals": 400,
                                "exec_3": 40_000,
                                "exec_50": 500_000,
                                "exec_200": 2_000_000,
                                "clean_wall_s": 2.0,
                                "incr_wall_s": 0.4,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "head": {
                                "status": "ok",
                                "wasm_size_bytes": 103_000,  # +3.0% (> 2.0% strict gate)
                                "gzip_size_bytes": 42_000,
                                "code_bytes": 82_000,
                                "static_instrs": 10_300,  # +3.0% (> 2.0% strict gate)
                                "locals": 410,
                                "exec_3": 41_200,  # +3.0% (> 2.0% strict gate)
                                "exec_50": 515_000,  # +3.0% (> 2.0% strict gate)
                                "exec_200": 2_060_000,  # +3.0% (> 2.0% strict gate)
                                "clean_wall_s": 2.06,  # +3.0% (<= 5.0% timing threshold -> OK)
                                "incr_wall_s": 0.412,  # +3.0% (<= 5.0% timing threshold -> OK)
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                        }
                    ],
                }
            },
        }

        regs, _ = bench.analyze_report_findings(report, 5.0)
        metrics = {r["metric"] for r in regs}
        self.assertEqual(
            metrics,
            {
                "O3+LTO wasm size",
                "O3+LTO static instrs",
                "O3+LTO exec 3L",
                "O3+LTO exec 50L",
                "O3+LTO exec 200L",
            },
        )
        self.assertNotIn("O3+LTO clean build", metrics)
        self.assertNotIn("O3+LTO incr build", metrics)
        self.assertTrue(all("2.0% threshold" in r["detail"] for r in regs))

        md = bench.render_markdown(report)
        self.assertIn("**Deterministic gate:** `2.0%`", md)
        self.assertIn("+3.0% :warning: / +3.0% :warning: / +3.0% :warning: / +3.0% :warning: / +3.0% :warning: / +3.0% / +3.0%", md)

    def test_shopify_hard_fail_on_production_limits_even_without_relative_regression(self) -> None:
        # Head exceeds 256 KB size limit and 11,000,000 instruction limit with 0% delta vs baseline
        # -> MUST still emit hard-failure regressions (severity == "failure")!
        report = {
            "schema_version": 1,
            "generated_at": "2026-12-12T00:00:00Z",
            "host": {"target": "x86_64-unknown-linux-gnu"},
            "refs": self._base_refs(),
            "config": {"max_regression_pct": 5.0, "max_ir_regression_pct": 2.0},
            "suites": {
                "shopify": {
                    "status": "ok",
                    "toolchain": "nightly-2026-11-13",
                    "target": "wasm32-wasip1",
                    "runner": "python-wasmtime",
                    "size_limit_bytes": bench.SHOPIFY_SIZE_LIMIT,
                    "instr_limit": bench.SHOPIFY_INSTR_LIMIT,
                    "profiles": [
                        {
                            "profile": "O3",
                            "status": "ok",
                            "identical_json": True,
                            "json_mismatches": [],
                            "cargo": {
                                "status": "ok",
                                "wasm_size_bytes": 150_000,
                                "gzip_size_bytes": 55_000,
                                "static_instrs": 14_000,
                                "exec_3": 50_000,
                                "exec_50": 600_000,
                                "exec_200": 3_000_000,
                                "clean_wall_s": 3.0,
                                "incr_wall_s": 0.5,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "baseline": {
                                "status": "ok",
                                "wasm_size_bytes": bench.SHOPIFY_SIZE_LIMIT + 1024,
                                "gzip_size_bytes": 90_000,
                                "static_instrs": 25_000,
                                "exec_3": 100_000,
                                "exec_50": 2_000_000,
                                "exec_200": bench.SHOPIFY_INSTR_LIMIT + 50_000,
                                "clean_wall_s": 2.0,
                                "incr_wall_s": 0.4,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                            "head": {
                                "status": "ok",
                                "wasm_size_bytes": bench.SHOPIFY_SIZE_LIMIT + 1024,
                                "gzip_size_bytes": 90_000,
                                "static_instrs": 25_000,
                                "exec_3": 100_000,
                                "exec_50": 2_000_000,
                                "exec_200": bench.SHOPIFY_INSTR_LIMIT + 50_000,
                                "clean_wall_s": 2.0,
                                "incr_wall_s": 0.4,
                                "output_matches_cargo": True,
                                "fallbacks": 0,
                            },
                        }
                    ],
                }
            },
        }
        regs, _ = bench.analyze_report_findings(report, 5.0)
        by_metric = {r["metric"]: r for r in regs}
        self.assertEqual(set(by_metric.keys()), {"O3 wasm size limit", "O3 exec 200L limit"})
        self.assertEqual(by_metric["O3 wasm size limit"]["severity"], "failure")
        self.assertEqual(by_metric["O3 exec 200L limit"]["severity"], "failure")
        self.assertTrue(bench._has_blocking_regressions(regs))


class LaravelRustTests(unittest.TestCase):
    def test_pinned_chirper_is_opt_in(self) -> None:
        for group in ("all", "core", "external", "rust-apps"):
            self.assertNotIn("laravel-rust", bench.validate_suite_list(group))
        self.assertEqual(bench.validate_suite_list("laravel,laravel-rust"), ["laravel", "laravel-rust"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = {"manifest": {"ref": "test", "toolchains": ["1.100.1"]}}
            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=bundle),
                patch.object(bench, "clone_or_use_repo", return_value=(root, None)) as clone,
                patch.object(bench, "run_cargo_project_suite", return_value={"status": "skipped"}) as cargo,
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
            ):
                bench.main(["--only", "laravel-rust", "--baseline-bin-dir", tmp, "--head-bin-dir", tmp])
            self.assertEqual(clone.call_args.args[0], "https://github.com/laravel/laravel-framework-benchmarking-2026.git")
            self.assertEqual(clone.call_args.kwargs["ref"], "820bd6cde24f4b7cd7d0956874f724309ea0cb3e")
            self.assertEqual(cargo.call_args.args[1], root / "laravel-rust")
            self.assertEqual(cargo.call_args.args[3], bench.DEFAULT_STABLE_TOOLCHAIN)
            self.assertEqual(cargo.call_args.kwargs["build_extra_args"], ["--locked"])
            self.assertEqual(cargo.call_args.kwargs["binary_name"], "chirper-laravel-rust")

    def test_mysql_cleanup_on_failure(self) -> None:
        with (
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run,
            patch.object(subprocess, "check_output", return_value="127.0.0.1:49152"),
            self.assertRaisesRegex(RuntimeError, "migration"),
            chirper.mysql("podman", "2,3") as url,
        ):
            self.assertTrue(url.endswith("@127.0.0.1:49152/chirper"))
            raise RuntimeError("migration failed")
        start = run.call_args_list[0].args[0]
        self.assertIn("--rm", start)
        self.assertIn("--tmpfs", start)
        self.assertEqual(run.call_args.args[0], ["podman", "rm", "-fv", start[start.index("--name") + 1]])

    def test_wrk_errors_invalidate_a_sample(self) -> None:
        result = subprocess.CompletedProcess([], 0, stdout='{"requests":123,"errors":1}\n')
        with patch.object(subprocess, "run", return_value=result), self.assertRaisesRegex(RuntimeError, "wrk"):
            chirper.measure("http://127.0.0.1", 1, 2, 16, False)

    def test_interleaved_http_and_json_parity(self) -> None:
        from contextlib import nullcontext

        bins = {key: Path(key) for key in chirper.LABELS}
        with (
            patch.object(chirper, "cpu_groups", return_value=[[n, n + 8] for n in range(8)]),
            patch.object(sys, "platform", "linux"),
            redirect_stderr(io.StringIO()),
            patch.object(shutil, "which", side_effect=lambda exe: exe),
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)),
            patch.object(chirper, "mysql", return_value=nullcontext("test")) as db,
            patch.object(chirper, "server", return_value=nullcontext(123)) as server,
            patch.object(chirper, "fixture", return_value={"id": 200}) as fixture,
            patch.object(chirper, "measure", return_value={"req_s": 100}),
        ):
            http = chirper.benchmark(bins, Path("."), 3)
            db.assert_called_once_with("podman", "4,12,5,13,6,14")
            self.assertTrue(http["identical_json"])
            self.assertEqual([p["cpus"] for p in http["profiles"]], [[0], [0, 1, 2, 3]])
            order = [c.args[0].name for c in server.call_args_list]
            self.assertEqual(order, ["cargo", "baseline", "head", "baseline", "head", "cargo", "head", "cargo", "baseline"] * 2)
            fixture.side_effect = [{"id": 200}, {"id": 199}]
            with self.assertRaisesRegex(ValueError, "baseline JSON"):
                chirper.benchmark(bins, Path("."), 1)
        suite = {"status": "ok", "http": http, **{label: {"status": "ok"} for label in bins}}
        report = {"suites": {"laravel-rust": suite}}
        self.assertIn("4 CPU req/s", bench.render_markdown(report))
        suite["http"] = {"status": "failed", "reason": "head JSON differs from cargo"}
        failures, _ = bench.analyze_report_findings(report, 5.0)
        self.assertTrue(any(f["metric"] == "HTTP benchmark" and f["severity"] == "failure" for f in failures))


if __name__ == "__main__":
    unittest.main()
