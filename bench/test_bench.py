#!/usr/bin/env python3
"""Behavioral and invariant unit tests for bench/bench.py (zero external dependencies)."""

from __future__ import annotations

import concurrent.futures
import copy
import importlib.util
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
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


# ---------------------------------------------------------------------------
# Shared minimal fixture factories
# ---------------------------------------------------------------------------


def make_refs(base: str = "v0.2.0", head: str = "HEAD") -> dict:
    return {
        "baseline": {"label": base, "ref": base, "sha": "aaaaaaaaaa111111", "tag": base},
        "head": {"label": head, "ref": head, "sha": "bbbbbbbbbb222222", "tag": None},
    }


def make_report(suites: dict, *, target: str = "x86_64-unknown-linux-gnu", max_reg: float = 5.0, refs: dict | None = None, **cfg_extra) -> dict:
    return {"schema_version": 1, "generated_at": "2026-12-12T00:00:00Z", "host": {"target": target}, "refs": refs or make_refs(), "config": {"max_regression_pct": max_reg, **cfg_extra}, "suites": suites}


def make_bundle(root: Path, *, name: str = "forge", toolchains: tuple[str, ...] = ("nightly-2026-11-13",)) -> dict:
    forge_bin = root / name
    forge_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(forge_bin, 0o755)
    plugin = root / f"{name}-{bench.plugin_filename()}"
    plugin.write_bytes(b"so")
    return {"dir": root, "manifest": {"ref": "v0.2.0", "label": "v0.2.0", "git_sha": "abc1234567", "toolchains": list(toolchains)}, "forge_bin": forge_bin, "plugins": {tc: plugin for tc in toolchains}}


def make_timed(rc: int = 0, wall: float = 0.5, cpu: float | None = None, stdout: str = "", stderr: str = "", timed_out: bool = False) -> dict:
    c = wall if cpu is None else cpu
    return {"returncode": rc, "timed_out": timed_out, "wall_s": wall, "cpu_s": c, "utime_s": c * 0.8, "stime_s": c * 0.2, "stdout": stdout, "stderr": stderr}


def make_side(status: str = "ok", **overrides) -> dict:
    return {"status": status, "cold_wall_s": 5.0, "warm_wall_s": 0.5, "noop_wall_s": 0.05, "binary_size_bytes": 1_000_000, "stripped_size_bytes": 800_000, "fallbacks": 0, **overrides}


def make_prog_side(compiled: bool = True, **overrides) -> dict:
    return {"compiled": compiled, "compile_wall_s": 0.3, "binary_size_bytes": 100_000 if compiled else None, "runtime_median_s": 0.2 if compiled else None, "runtime_error": None, "output_matches_cargo": compiled, **overrides}


def make_shopify_side(status: str = "ok", **overrides) -> dict:
    return {"status": status, "wasm_size_bytes": 100_000, "gzip_size_bytes": 40_000, "code_bytes": 80_000, "static_instrs": 10_000, "locals": 400, "exec_3": 40_000, "exec_50": 500_000, "exec_200": 2_000_000, "clean_wall_s": 2.0, "incr_wall_s": 0.4, "output_matches_cargo": status == "ok", "fallbacks": 0, **overrides}


def make_poq_sc(wall: float = 1.0, cpu: float = 1.0, n: int = 1, **overrides) -> dict:
    return {
        "status": "ok", "runs_total": n, "runs_ok": n, "runs_failed": 0,
        "wall_median_s": wall, "wall_min_s": wall, "wall_max_s": wall, "wall_samples_s": [wall] * n,
        "cpu_median_s": cpu, "cpu_min_s": cpu, "cpu_max_s": cpu, "cpu_samples_s": [cpu] * n,
        "fallbacks": 0, "whole_build_fallback": False, "fallback_details": bench._empty_fallback(), "error": None,
        **overrides,
    }


def make_poq_variant(scale: float = 1.0, *, fail_body: bool = False, extra_fb: int = 0, web_sz: int = 10_000_000) -> dict:
    scs = {
        "cold-build": make_poq_sc(30.0 * scale, 90.0 * scale),
        "noop": make_poq_sc(0.5 * scale, 0.5 * scale, 5),
        "edit-build-body": make_poq_sc(0.0, 0.0, 3, status="failed", runs_ok=0, runs_failed=3, wall_median_s=None, wall_samples_s=[], cpu_median_s=None, cpu_samples_s=[], error="error: rustc crashed") if fail_body else make_poq_sc(2.0 * scale, 4.0 * scale, 3),
        "edit-build-iface": make_poq_sc(6.0 * scale, 15.0 * scale, 3),
        "first-test-build": make_poq_sc(25.0 * scale, 80.0 * scale),
        "edit-test-build": make_poq_sc(5.0 * scale, 12.0 * scale, 3),
        "release": make_poq_sc(60.0 * scale, 180.0 * scale),
        "second-checkout": make_poq_sc(
            3.0 * scale, 4.0 * scale,
            disk={"checkout1_target": {"apparent_bytes": 500_000_000, "allocated_bytes": 500_000_000}, "checkout2_target": {"apparent_bytes": 500_000_000, "allocated_bytes": 50_000_000}, "forge_home": {"apparent_bytes": 450_000_000, "allocated_bytes": 450_000_000}, "combined": {"apparent_bytes": 1_450_000_000, "allocated_bytes": 1_000_000_000}},
            store_stats={"hits": 126, "misses": 1, "stored": 1, "hit_rate_pct": 99.21, "hits_clone": 0, "hits_hardlink": 126, "hits_copy": 0, "hits_other": 0, "hit_bytes_total": 1_600_000_000, "source": "verbose"},
        ),
        "edit-first-after-worktree": make_poq_sc(4.0 * scale, 8.0 * scale),
        "edit-second-after-worktree": make_poq_sc(2.0 * scale, 4.0 * scale),
    }
    return {
        "status": "failed" if fail_body else "ok", "scenarios": scs, "first_vs_second_edit_ratio": 2.0,
        "release_binaries": {"poquelin-web": {"binary_size_bytes": web_sz, "stripped_size_bytes": web_sz // 2}, "poquelin-demo": {"binary_size_bytes": 8_000_000, "stripped_size_bytes": 4_000_000}},
        "fallbacks": extra_fb, "whole_build_fallback": False, "fallback_details": {**bench._empty_fallback(), "count": extra_fb},
        "forge_fallback_warnings": {"total_unique_crates": extra_fb, "whole_build_fallback": False, "crates": [], "by_scenario": {"second-checkout": {"count": extra_fb}} if extra_fb else {}},
        "error": "edit-build-body: error: rustc crashed" if fail_body else None,
    }


def make_wts_sc(wall: float = 1.0, rss: int = 200_000_000, rustc_n: int = 1, *, workers: int = 1, alloc_bytes: int | None = None, store_stats: dict | None = None) -> dict:
    return {
        "status": "ok", "parallel_workers": workers, "runs_total": workers, "runs_ok": workers, "runs_failed": 0,
        "wall_s": wall, "wall_median_s": wall, "worker_wall_s": [wall] * workers,
        "cpu_s": wall * workers, "cpu_median_s": wall * workers, "worker_cpu_s": [wall] * workers,
        "peak_rss_bytes": rss, "peak_concurrent_rustc": rustc_n, "peak_concurrent_procs": rustc_n + workers,
        "rss_samples": 20, "rss_sampler": "procfs",
        "disk": {"combined": {"allocated_bytes": alloc_bytes, "apparent_bytes": alloc_bytes * 2}} if alloc_bytes is not None else None,
        "store_stats": store_stats, "fallbacks": 0, "whole_build_fallback": False, "fallback_details": bench._empty_fallback(), "error": None,
    }


def make_wts_variant(*, scale: float = 1.0, e1_wall: float = 1.5, e2_wall: float = 1.2, div_rss: int = 800_000_000, cold_disk: int = 500_000_000, is_forge: bool = True, extra_fb: int = 0) -> dict:
    st = {"hits": 60, "misses": 20, "stored": 20, "hit_rate_pct": 75.0, "hits_clone": 0, "hits_hardlink": 60, "hits_copy": 0, "hits_other": 0, "hit_bytes_total": 120_000_000, "source": "verbose"} if is_forge else None
    scs = {
        "parallel-4wt-cold": make_wts_sc(12.0 * scale, 900_000_000, 8, workers=4, alloc_bytes=cold_disk, store_stats=st),
        "parallel-4wt-divergent-edits": make_wts_sc(6.0 * scale, div_rss, 4, workers=4, alloc_bytes=cold_disk + 20_000_000),
        "second-checkout": make_wts_sc(1.5 * scale, 200_000_000, 1, alloc_bytes=cold_disk // 2, store_stats=st),
        "edit-first-after-worktree": make_wts_sc(e1_wall, 300_000_000, 1),
        "edit-second-after-worktree": make_wts_sc(e2_wall, 250_000_000, 1),
    }
    return {
        "status": "ok", "scenarios": scs, "first_vs_second_edit_ratio": round(e1_wall / e2_wall, 3),
        "fallbacks": extra_fb, "whole_build_fallback": False, "fallback_details": {**bench._empty_fallback(), "count": extra_fb},
        "forge_fallback_warnings": {"total_unique_crates": extra_fb, "whole_build_fallback": False, "crates": [], "by_scenario": {"parallel-4wt-cold": {"count": extra_fb}} if extra_fb else {}},
        "error": None,
    }


# ---------------------------------------------------------------------------
# 1. Validation, sharding & CLI parsing
# ---------------------------------------------------------------------------


class ValidationAndShardingTests(unittest.TestCase):
    def test_shard_partitioning_and_spec_parsing(self) -> None:
        items = list(range(500))
        s10_a = [bench.shard_items(items, i, 10) for i in range(1, 11)]
        self.assertEqual(s10_a, [bench.shard_items(items, i, 10) for i in range(1, 11)])
        self.assertTrue(all(len(s) == 50 for s in s10_a))
        self.assertEqual(sorted(x for s in s10_a for x in s), items)

        s7 = [bench.shard_items(items, i, 7) for i in range(1, 8)]
        self.assertLessEqual(max(len(s) for s in s7) - min(len(s) for s in s7), 1)
        self.assertEqual(sorted(x for s in s7 for x in s), items)

        s_over = [bench.shard_items(["a", "b", "c"], i, 5) for i in range(1, 6)]
        self.assertEqual(s_over, [["a"], ["b"], ["c"], [], []])

        self.assertEqual(bench.parse_shard_spec(" 1 / 10 "), (1, 10))
        for bad in ("0/10", "11/10", "1/0", "-1/5", "abc", "1/2/3", ""):
            with self.assertRaises(ValueError):
                bench.parse_shard_spec(bad)

    def test_git_ref_security_validation(self) -> None:
        for ok in ("HEAD", "main", "v0.1.3", "v1.2.3-rc.1", "origin/main", "feat/x", "350e754a", "HEAD~1", "HEAD^2", "refs/tags/v0.1.3"):
            self.assertEqual(bench.validate_git_ref(ok), ok)
        for bad in ("", "-n", "--upload-pack=id", "main; rm -rf /", "$(id)", "`id`", "../etc", "a..b", "HEAD@{1}", "a.lock", "a/", "a.", "a//b", "a b", "a\nb", "a\x00b", "https://x/y.git"):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                bench.validate_git_ref(bad)

    def test_suite_compare_shopify_and_numeric_validators(self) -> None:
        self.assertEqual(bench.validate_suite_list("all"), list(bench.ALL_SUITES))
        self.assertEqual(bench.validate_suite_list("core"), list(bench.FAST_SUITES))
        self.assertEqual(bench.validate_suite_list("external"), ["laravel", "freya"])
        self.assertEqual(bench.validate_suite_list("rust-apps"), ["ripgrep", "typst"])
        for bad in ("bun", "laravel-rust", "programs,nonexistent"):
            with self.assertRaises(ValueError):
                bench.validate_suite_list(bad)

        self.assertEqual(bench.validate_compare_list(" BLAZE , cranelift , blaze "), ["blaze", "cranelift"])
        self.assertEqual(bench.validate_compare_list(""), [])
        with self.assertRaises(ValueError):
            bench.validate_compare_list("llvm")

        self.assertEqual(bench.validate_shopify_profiles("O3,Oz+LTO,Oz+LTO+std,O3"), ["O3", "Oz+LTO", "Oz+LTO+std"])
        with self.assertRaises(ValueError):
            bench.validate_shopify_profiles("O3,bogus")

        for fn, ok_vals, bad_vals in (
            (bench.validate_max_regression_pct, (0, 5.5), (float("nan"), float("inf"), -0.1, True)),
            (bench.validate_noise_floor_ms, (0, 2.5), (-1.0, float("nan"), float("inf"), True)),
            (bench.validate_top_crates, (1, 500, 1000), (0, -1, 1001, True)),
            (bench.validate_worktree_count, (2, 4, 16), (1, 99, True)),
            (bench.validate_rss_sample_ms, (10.0, 50, 5000.0), (1.0, 6000.0, float("nan"), True)),
        ):
            for v in ok_vals:
                fn(v)
            for v in bad_vals:
                with self.assertRaises(ValueError):
                    fn(v)
        self.assertEqual(bench.validate_cachegrind_mode("AUTO"), "auto")
        with self.assertRaises(ValueError):
            bench.validate_cachegrind_mode("invalid")

    def test_cli_parser_defaults_and_overrides(self) -> None:
        ap = bench.build_parser()
        defaults = ap.parse_args([])
        self.assertEqual(defaults.runtime_runs, bench.DEFAULT_RUNTIME_RUNS)
        self.assertEqual(defaults.cachegrind, "auto")
        self.assertEqual(defaults.cachegrind_timeout, 300)
        self.assertEqual(defaults.laravel_ref, bench.DEFAULT_LARAVEL_REF)
        self.assertEqual(defaults.freya_ref, bench.DEFAULT_FREYA_REF)
        self.assertEqual(defaults.poquelin_ref, bench.DEFAULT_POQUELIN_REF)
        parsed = ap.parse_args([
            "--only", "worktree-stress", "--compare", "cranelift,blaze", "--blaze-bin", "/opt/blaze",
            "--worktree-stress-worktrees", "6", "--rss-sample-ms", "25", "--laravel-ref", "",
        ])
        self.assertEqual(parsed.compare, "cranelift,blaze")
        self.assertEqual(parsed.blaze_bin, "/opt/blaze")
        self.assertEqual(parsed.worktree_stress_worktrees, 6)
        self.assertEqual(parsed.rss_sample_ms, 25.0)
        self.assertEqual(parsed.laravel_ref, "")


# ---------------------------------------------------------------------------
# 2. Parsing, process execution, RSS sampling, filesystem & cleanup
# ---------------------------------------------------------------------------


class ParsingAndProcessTests(unittest.TestCase):
    def test_parse_forge_fallbacks_formats_dedup_parens_and_whole_build(self) -> None:
        stderr = "\n".join([
            "\x1b[33mforge: warning: the Forge backend cannot compile `ring` yet (inline asm (x86_64)): using LLVM for that crate\x1b[0m",
            "forge: warning: the Forge backend panicked on `unwrap_c` (called `Option::unwrap()` on `None`): using LLVM for that crate",
            "forge: warning: the Forge backend cannot compile `ring` yet (inline asm) in an earlier build: `ring` is compiled with LLVM",
            "forge: warning: the proc-macro `mac`, compiled by the Forge backend, failed to load (missing dep): using LLVM for it",
            "forge: warning: falling back to LLVM for `legacy` (unsupported)",
        ])
        fb = bench.parse_forge_fallbacks(stderr)
        self.assertFalse(fb["whole_build_fallback"])
        self.assertEqual([c["crate"] for c in fb["crates"]], ["ring", "unwrap_c", "mac", "legacy"])
        self.assertEqual(fb["crates"][1]["reason"], "called `Option::unwrap()` on `None`")

        wfb = bench.parse_forge_fallbacks("forge: warning: plugin missing: compiling everything with LLVM\n")
        self.assertTrue(wfb["whole_build_fallback"])
        self.assertEqual(wfb["count"], 1)
        self.assertEqual(bench.parse_forge_fallbacks("Finished release in 1.2s")["count"], 0)

    def test_parse_and_merge_forge_store_stats_and_human_bytes(self) -> None:
        verbose = "\n".join([
            "forge:   hit serde 10000 120 clone",
            "forge:   hit regex 25000 340 hardlink",
            "forge:   hit memchr 5000 50 link",
            "forge:   hit syn 40000 800 copy",
            "forge:   miss wt_engine 12000 450 stored",
            "forge:   miss proc_x 1000 10 embeds workspace path",
            "forge:   cc-hit foo.c 100 5 hit",
            "forge:   cc-miss bar.c 200 20 miss",
        ])
        st = bench.parse_forge_store_stats(verbose)
        self.assertEqual((st["source"], st["hits"], st["misses"], st["stored"]), ("verbose", 4, 2, 1))
        self.assertEqual((st["hits_clone"], st["hits_hardlink"], st["hits_copy"]), (1, 2, 1))
        self.assertEqual((st["hit_bytes_total"], st["hit_rustc_ms_saved"]), (80000, 1310))
        self.assertEqual((st["native_hits"], st["native_misses"]), (1, 1))

        summary = "forge: 126 units from the store (1.59 GB copied; 240.1 s of rustc skipped), 1 compiled (1 added to the store)\n"
        st_sum = bench.parse_forge_store_stats(summary)
        self.assertEqual((st_sum["source"], st_sum["hits_copy"], st_sum["hit_bytes_copy"]), ("summary", 126, 1_590_000_000))
        self.assertEqual(bench._parse_human_bytes("512 kB"), 512_000)
        self.assertEqual(bench._parse_human_bytes("512 KiB"), 512 * 1024)
        merged = bench.merge_forge_store_stats([st, st_sum])
        self.assertEqual((merged["hits"], merged["hits_copy"], merged["source"]), (130, 127, "verbose"))

    def test_error_snippet_env_cleanup_symlinks_and_disk_usage(self) -> None:
        raw = "\x1b[31merror[E0425]\x1b[0m: missing `x`\n" + ("noise\n" * 20) + "error: could not compile `demo`\n"
        snip = bench.extract_error_snippet(raw, max_chars=100)
        self.assertIn("error[E0425]", snip)
        self.assertIn("; ", snip)
        self.assertNotIn("\x1b[", snip)
        self.assertLessEqual(len(snip), 100)

        with patch.dict(os.environ, {"PATH": "/usr/bin", "RUSTC_WRAPPER": "sccache", "RUSTFLAGS": "-Cfoo", "CARGO_BUILD_BUILD_DIR": "/x"}):
            env = bench.clean_base_env({"FORGE_HOME": "/iso"})
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(Path.home() / ".cargo" / "bin"))
            self.assertNotIn("RUSTC_WRAPPER", env)
            self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
            self.assertEqual(env["FORGE_HOME"], "/iso")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_proj"
            (src / "src").mkdir(parents=True)
            (src / "target").mkdir()
            (src / "target" / "skip.bin").write_bytes(b"x" * 100)
            (src / "nested" / "target").mkdir(parents=True)
            (src / "nested" / "target" / "keep.txt").write_text("ok", encoding="utf-8")
            real_rs = src / "src" / "z_real.rs"
            real_rs.write_text("fn main() {}\n", encoding="utf-8")
            os.symlink("../../dangling", src / "src" / "a_dangling.rs")
            os.symlink("z_real.rs", src / "src" / "b_alias.rs")

            dst = root / "dst_proj"
            bench.copy_project_tree(src, dst, ignore_names=(".git",), ignore_root_only=("target",))
            self.assertTrue((dst / "src" / "a_dangling.rs").is_symlink())
            self.assertFalse((dst / "target").exists())
            self.assertTrue((dst / "nested" / "target" / "keep.txt").is_file())
            self.assertEqual(bench.find_leaf_rs_file(dst), dst / "src" / "z_real.rs")

            # Hardlink dedup & read-only cleanup
            d1, d2 = root / "d1", root / "d2"
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / "a.rlib"
            f1.write_bytes(b"x" * 65536)
            os.link(f1, d2 / "a.rlib")
            (d2 / "b.bin").write_bytes(b"y" * 16384)
            u1, u2, ub = bench.measure_disk_usage(d1), bench.measure_disk_usage(d2), bench.measure_disk_usage([d1, d2])
            self.assertEqual(ub["unique_inodes"], 2)
            self.assertEqual(ub["allocated_bytes"], u2["allocated_bytes"])
            self.assertLess(ub["allocated_bytes"], u1["allocated_bytes"] + u2["allocated_bytes"])
            os.chmod(f1, stat.S_IRUSR)
            self.assertEqual(bench.cleanup_directory(d1), 65536)
            self.assertFalse(d1.exists())

    def test_run_timed_timeout_kills_group_cpu_isolation_utf8_and_grandchild_pipe(self) -> None:
        # 1. Process-group kill on timeout
        res = bench.run_timed(["sh", "-c", "sleep 30 & echo $!; wait"], timeout=1)
        self.assertTrue(res["timed_out"])
        self.assertEqual(res["returncode"], 124)
        gc_pid = int(next(ln.strip() for ln in res["stdout"].splitlines() if ln.strip().isdigit()))
        alive = True
        for _ in range(10):
            try:
                os.kill(gc_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        self.assertFalse(alive, f"grandchild {gc_pid} survived timeout")

        # 2. Per-child wait4 CPU isolation under concurrent load
        burn = [sys.executable, "-c", "s=0\nfor i in range(800000): s+=i*i\nprint(s)"]
        nap = [sys.executable, "-c", "import time; time.sleep(0.18); print('ok')"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            r_nap = pool.submit(bench.run_timed, nap, timeout=10).result()
            r_burn = pool.submit(bench.run_timed, burn, timeout=10).result()
        self.assertAlmostEqual(r_burn["cpu_s"], r_burn["utime_s"] + r_burn["stime_s"], places=9)
        self.assertLess(r_nap["cpu_s"], r_nap["wall_s"] * 0.75)
        self.assertGreater(r_burn["cpu_s"], r_nap["cpu_s"])

        # 3. Invalid UTF-8 replacement & grandchild holding stdout pipe
        utf8_res = bench.run_timed([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok-\\xff-end\\n')"], timeout=10)
        self.assertEqual(utf8_res["stdout"], "ok-\ufffd-end\n")
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "gc.pid"
            code = (
                "import subprocess, sys, pathlib\n"
                "sys.stdout.write('early\\n'); sys.stdout.flush()\n"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], stdout=sys.stdout, stderr=subprocess.DEVNULL)\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            )
            res_gc = bench.run_timed([sys.executable, "-c", code], timeout=10, drain_timeout=0.3)
            try:
                self.assertEqual((res_gc["returncode"], res_gc["stdout"]), (0, "early\n"))
            finally:
                if pid_file.is_file():
                    try:
                        os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)
                    except (OSError, ValueError):
                        pass

    def test_process_tree_sampler_procfs_macos_ps_and_parallel_timed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td)
            for pid, comm, ppid, pgid, pages in (
                (100, "cargo", 1, 100, 1000),
                (101, "forge (wrap)", 100, 100, 500),
                (102, "rustc", 101, 100, 4000),
                (103, "rustc", 1, 100, 3000),  # reparented in pgid=100
                (999, "rustc", 1, 999, 99999),  # unrelated
            ):
                pdir = proc_root / str(pid)
                pdir.mkdir()
                fields = ["S", str(ppid), str(pgid)] + ["0"] * 18 + [str(pages), "0"]
                (pdir / "stat").write_text(f"{pid} ({comm}) {' '.join(fields)}\n", encoding="utf-8")
            tbl = bench._snapshot_linux_procfs(proc_root, page_size=4096)
            self.assertEqual(bench._compute_tree_metrics({100}, tbl), (8500 * 4096, 2, 4))

        ps_tbl = bench._parse_macos_ps_output("100 1 100 1024 /bin/cargo\n101 100 100 5120 /My Dir/bin/rustc\n888 1 888 9999 /bin/rustc\n")
        self.assertEqual(bench._compute_tree_metrics({100}, ps_tbl), (6144 * 1024, 1, 2))

        specs = [{"cmd": [sys.executable, "-c", "import time; b=bytearray(2*1024*1024); b[0]=1; time.sleep(0.15)"]} for _ in range(2)]
        batch = bench.run_parallel_timed(specs, timeout=30, sample_interval_s=0.05)
        self.assertEqual(len(batch["workers"]), 2)
        self.assertGreater(batch["rss"]["peak_rss_bytes"], 0)


# ---------------------------------------------------------------------------
# 3. Git repos, bundles & main() error handling
# ---------------------------------------------------------------------------


class GitRepoAndBundleTests(unittest.TestCase):
    def test_load_prebuilt_bundle_exact_toolchain_and_synbench_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root / "bin").mkdir()
            (root / "backend" / "nightly-2026-11-13").mkdir(parents=True)
            (root / "bin" / "forge").write_text("#!/bin/sh\n", encoding="utf-8")
            p_name = bench.plugin_filename()
            p_path = root / "backend" / "nightly-2026-11-13" / p_name
            p_path.write_bytes(b"elf")
            (root / "manifest.json").write_text(
                json.dumps({"ref": "v0.2.0", "forge_bin": "bin/forge", "plugins": {"nightly-2026-11-13": f"backend/nightly-2026-11-13/{p_name}"}}),
                encoding="utf-8",
            )
            bundle = bench.load_prebuilt_bundle(root)
            self.assertEqual(bench.resolve_plugin_for_tc(bundle, "nightly-2026-11-13"), p_path)
            self.assertIsNone(bench.resolve_plugin_for_tc(bundle, "nightly"))

            syn_dir = root / "bench" / "compile" / "synbench"
            (syn_dir / "src").mkdir(parents=True)
            (syn_dir / "src" / "main.rs").write_text("fn tiny() {}\n", encoding="utf-8")
            (syn_dir / "synbench-input.rs").write_text("fn staged() {}\n", encoding="utf-8")
            out = bench.prepare_synbench_input(root, root)
            self.assertEqual(out.read_text(encoding="utf-8"), "fn staged() {}\n")

    def test_clone_or_use_repo_pinned_sha_fail_closed_and_submodules(self) -> None:
        sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        wrong = "ffffffffffffffffffffffffffffffffffffffff"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cmds: list[list[str]] = []

            def make_fake(rev_out: str, rev_rc: int = 0):
                def _fake(cmd, **_kw):
                    cmds.append(list(cmd))
                    if list(cmd) == ["git", "rev-parse", "HEAD"]:
                        return make_timed(rc=rev_rc, stdout=rev_out, stderr="fatal" if rev_rc else "")
                    return make_timed()
                return _fake

            # Valid 40-char SHA verified before submodule update
            with patch.object(bench, "run_timed", side_effect=make_fake(f"{sha}\n")):
                dst, err = bench.clone_or_use_repo(bench.FREYA_REPO_URL, None, root / "ok", ref=sha.upper(), recurse_submodules=True)
            self.assertIsNone(err)
            self.assertEqual(dst, root / "ok")
            sub_cmd = ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"]
            self.assertLess(cmds.index(["git", "rev-parse", "HEAD"]), cmds.index(sub_cmd))

            # Mismatched SHA fails closed BEFORE submodule update
            cmds.clear()
            with patch.object(bench, "run_timed", side_effect=make_fake(f"{wrong}\n")):
                dst, err = bench.clone_or_use_repo(bench.FREYA_REPO_URL, None, root / "bad", ref=sha, recurse_submodules=True)
            self.assertIsNone(dst)
            self.assertIn("does not match pinned ref", err or "")
            self.assertNotIn(sub_cmd, cmds)

            # Branch ref skips SHA equality check
            cmds.clear()
            with patch.object(bench, "run_timed", side_effect=make_fake("")):
                dst, err = bench.clone_or_use_repo(bench.LARAVEL_REPO_URL, None, root / "br", ref="main")
            self.assertIsNone(err)
            self.assertNotIn(["git", "rev-parse", "HEAD"], cmds)

    def test_main_cleans_workdir_on_error_and_isolates_suite_exceptions(self) -> None:
        created: list[Path] = []
        orig_mkdtemp = tempfile.mkdtemp
        with (
            patch.object(tempfile, "mkdtemp", side_effect=lambda *a, **k: (created.append(Path(d := orig_mkdtemp(*a, **k))) or d)),
            patch.object(bench, "build_forge_artifacts", side_effect=RuntimeError("boom")),
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError):
                bench.main(["--build-only-to", "/tmp/unused", "--ref", "HEAD"])
        self.assertEqual(len(created), 1)
        self.assertFalse(created[0].exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = make_bundle(root)
            out_json = root / "out.json"
            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=bundle),
                patch.object(bench, "run_programs_suite", side_effect=RuntimeError("crash")),
                patch.object(bench, "run_cargo_project_suite", return_value={"status": "ok", "toolchain": "nightly-2026-11-13", "cargo": make_side(), "baseline": make_side(), "head": make_side()}),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = bench.main(["--only", "programs,realworld", "--baseline-bin-dir", str(root), "--head-bin-dir", str(root), "--json", str(out_json)])
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["suites"]["programs"]["status"], "error")
            self.assertEqual(data["suites"]["realworld"]["status"], "ok")
            self.assertTrue(any(r["suite"] == "programs" for r in data["regressions"]))


# ---------------------------------------------------------------------------
# 4. Statistics, interleaved runtime & Cachegrind Ir
# ---------------------------------------------------------------------------


class StatsCachegrindAndRuntimeTests(unittest.TestCase):
    def test_interleaved_runtime_rotation_warmup_cpu_and_mismatch(self) -> None:
        seen: list[tuple[str, list[str]]] = []
        idx = {"cargo": 0, "baseline": 0, "head": 0}
        walls = {"cargo": [0.99, 0.20, 0.21, 0.19], "baseline": [0.99, 0.25, 0.26, 0.24], "head": [0.99, 0.30, 0.31, 0.29]}
        cpus = {"cargo": [0.90, 0.18, 0.19, 0.17], "baseline": [0.90, 0.22, 0.23, 0.21], "head": [0.90, 0.27, 0.28, 0.26]}

        def fake_run(cmd, **_kw):
            lbl = Path(cmd[0]).name
            seen.append((lbl, list(cmd[1:])))
            i = idx[lbl]
            idx[lbl] = i + 1
            return make_timed(wall=walls[lbl][i], cpu=cpus[lbl][i], stdout="43\n" if lbl == "head" else "42\n")

        bins = {k: Path(f"/fake/{k}") for k in ("cargo", "baseline", "head")}
        with patch.object(bench, "run_timed", side_effect=fake_run):
            res = bench.interleaved_runtime(bins, [], runs=3, warmup=1, per_label_args={k: [f"--{k}"] for k in bins})
        self.assertEqual([x[0] for x in seen], ["cargo", "baseline", "head"] + ["cargo", "baseline", "head", "baseline", "head", "cargo", "head", "cargo", "baseline"])
        self.assertEqual(seen[0][1], ["--cargo"])
        self.assertNotIn(0.99, res["runs"]["cargo"]["samples_s"])
        self.assertAlmostEqual(res["runs"]["baseline"]["cpu_median_s"], 0.22, places=6)
        self.assertFalse(res["identical_stdout"])
        self.assertTrue(res["runs"]["baseline"]["output_matches_cargo"])
        self.assertFalse(res["runs"]["head"]["output_matches_cargo"])

    def test_statistics_mwu_wilcoxon_and_significance_gating(self) -> None:
        _, p7 = bench.mann_whitney_u_pvalue([1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17])
        self.assertAlmostEqual(p7, 2.0 / 3432.0, places=9)
        _, p_tie = bench.mann_whitney_u_pvalue([1.0] * 5, [1.0] * 5)
        self.assertAlmostEqual(p_tie, 1.0, places=6)
        _, p_lg = bench.mann_whitney_u_pvalue([float(i) for i in range(15)], [float(i + 100) for i in range(15)])
        self.assertLess(p_lg, 1e-5)

        _, wp7 = bench.wilcoxon_signed_rank_pvalue([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        self.assertAlmostEqual(wp7, 2.0 / 128.0, places=9)
        _, wp_tie = bench.wilcoxon_signed_rank_pvalue([0.1] * 7)
        self.assertAlmostEqual(wp_tie, 2.0 / 128.0, places=9)

        # Clean regression, VM-drift paired Wilcoxon, n=3 strict separation vs overlap
        self.assertTrue(bench.compare_timing_samples([1.00, 1.01, 1.00, 0.99, 1.00, 1.01, 1.00], [1.08, 1.09, 1.08, 1.07, 1.08, 1.09, 1.08])["is_regression"])
        drift = bench.compare_timing_samples([1.00, 1.01, 1.35, 1.32, 1.02, 1.00, 1.01], [1.08, 1.09, 1.46, 1.43, 1.10, 1.08, 1.09])
        self.assertTrue(drift["is_regression"] and drift["wilcoxon_p"] <= 0.05)
        self.assertTrue(bench.compare_timing_samples([1.000, 1.001, 1.002], [2.000, 2.001, 2.002])["is_regression"])
        self.assertFalse(bench.compare_timing_samples([1.000, 1.001, 1.200], [1.100, 1.101, 1.320])["is_regression"])

        # Fast significant regression (+1.15ms > 0.25ms sig floor) vs overlapping noise vs sub-0.25ms floor
        fast_sig = bench.compare_timing_samples([0.0046, 0.0047, 0.0046, 0.0045, 0.0046, 0.0047, 0.0046], [0.00575, 0.00585, 0.00575, 0.00565, 0.00575, 0.00585, 0.00575])
        self.assertTrue(fast_sig["is_regression"] and fast_sig["statistically_significant"])
        fast_noisy = bench.compare_timing_samples([0.0034, 0.00384, 0.0048, 0.0036, 0.0049, 0.0038, 0.0047], [0.00464, 0.0037, 0.0051, 0.0047, 0.0039, 0.00464, 0.0035])
        self.assertFalse(fast_noisy["is_regression"])
        sub_q = bench.compare_timing_samples([0.0010] * 7, [0.0011] * 7)
        self.assertFalse(sub_q["is_regression"])
        self.assertIn("0.25 ms noise floor", sub_q["filter_reason"] or "")

    def test_cachegrind_parse_detect_cleanup_and_batch_isolation(self) -> None:
        self.assertEqual(bench.parse_cachegrind_ir("events: Ir\nsummary: 412891032\n"), 412891032)
        self.assertEqual(bench.parse_cachegrind_ir("events: D1mr Ir Dw\nsummary: 100 987654321 50\n"), 987654321)
        self.assertEqual(bench.parse_cachegrind_ir("", "==43== I refs: 12,345,678\n"), 12345678)
        self.assertIsNone(bench.parse_cachegrind_ir("garbage", "none"))

        with (
            patch.object(bench, "is_linux_x86_64", return_value=True),
            patch.object(bench.shutil, "which", return_value="/usr/bin/valgrind"),
            patch.object(bench.subprocess, "run", side_effect=[
                subprocess.CompletedProcess([], 0, "valgrind-3.22.0\n", ""),
                subprocess.CompletedProcess([], 0, "--cache-sim=no|yes\n", ""),
            ]),
        ):
            cfg = bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="auto", timeout_s=45)
        self.assertTrue(cfg["available"] and cfg["cache_sim_disabled"] and cfg["timeout_s"] == 45)
        with patch.object(bench, "is_linux_x86_64", return_value=False):
            self.assertFalse(bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="auto")["available"])
        self.assertFalse(bench.detect_cachegrind({"PATH": "/usr/bin"}, mode="off")["available"])

        created: list[Path] = []

        def fake_cg(cmd, **_kw):
            p = Path(next(a for a in cmd if a.startswith("--cachegrind-out-file=")).split("=", 1)[1])
            created.append(p)
            p.write_text("events: Ir\nsummary: 555111222\n", encoding="utf-8")
            return make_timed(wall=0.4)

        with patch.object(bench, "run_timed", side_effect=fake_cg):
            self.assertEqual(bench.measure_cachegrind_ir(Path("/bin/x"), [], cfg)["ir"], 555111222)
        self.assertFalse(created[-1].exists())

        with patch.object(bench, "measure_cachegrind_ir", side_effect=lambda bp, *a, **k: (_ for _ in ()).throw(OSError("full")) if bp == Path("/bad") else {"ir": 42, "wall_s": 0.1, "error": None}):
            bres = bench.measure_cachegrind_ir_batch([("bad", Path("/bad"), [], None, None), ("ok", Path("/ok"), [], None, None)], cfg, max_workers=1)
        self.assertIn("OSError: full", bres["bad"]["error"] or "")
        self.assertEqual(bres["ok"]["ir"], 42)


# ---------------------------------------------------------------------------
# 5. Regression vs failure gating, Markdown escaping/cap & report merging
# ---------------------------------------------------------------------------


class RegressionGatingMergeAndMarkdownTests(unittest.TestCase):
    def test_markdown_escaping_and_byte_cap(self) -> None:
        escaped = bench.escape_md_cell("crate|pipe[link](x)![img](y)<script>`code`\nline2")
        self.assertNotIn("\n", escaped)
        for seq in ("\\|", "\\[", "\\]", "\\<", "\\>", "\\`", "\\!"):
            self.assertIn(seq, escaped)

        crates = [
            {
                "rank": i + 1, "name": f"evil|[{i}]<tag>`x`" if i == 0 else f"c_{i}", "version": "1.0.0", "status": "tested",
                "cargo": {"passed": True, "wall_s": 1.0}, "baseline": {"passed": True, "wall_s": 1.0, "fallbacks": 0},
                "head": {"passed": False, "wall_s": 1.0, "fallbacks": 0, "error": f"err | <tag> ![img](y) {'A' * 160}"},
            }
            for i in range(40)
        ]
        rep = make_report({"top500": {"status": "ok", "crates": crates, "summary": bench.aggregate_top500_results(crates)}})
        md = bench.render_markdown(rep)
        self.assertIn("\\<tag\\>", md)
        self.assertNotIn("![img]", md)
        capped = bench.render_markdown(rep, max_bytes=2048)
        self.assertLessEqual(len(capped.encode("utf-8")), 2048)
        self.assertIn("Report truncated", capped)

    def test_failed_build_gating_never_compares_metrics_and_classifies_failures(self) -> None:
        # All failed (cargo + baseline + head) -> external_failure only, never timing/size regression
        rep_ext = make_report({
            "freya": {
                "status": "failed", "toolchain": "1.100.1",
                "cargo": make_side("failed", cold_wall_s=120.0, error="upstream err"),
                "baseline": make_side("failed", cold_wall_s=70.0, binary_size_bytes=1000, error="old err"),
                "head": make_side("failed", cold_wall_s=97.0, binary_size_bytes=2000, fallbacks=2, error="upstream err"),
            },
            "programs": {
                "status": "compile_failed",
                "programs": [{"name": "broken", "status": "compile_failed", "cargo": make_prog_side(False, error="syntax"), "baseline": make_prog_side(False), "head": make_prog_side(False, compile_wall_s=0.9)}],
            },
        })
        regs, _ = bench.analyze_report_findings(rep_ext, 5.0)
        self.assertFalse(bench._has_blocking_regressions(regs))
        self.assertEqual({(r["suite"], r["severity"]) for r in regs}, {("freya", "external_failure"), ("programs", "external_failure")})
        md = bench.render_markdown(rep_ext)
        self.assertIn("External / Environment Failures", md)
        self.assertNotIn(":warning:", md)

        # Cargo ok + head failed -> blocking failure (NO timing/size deltas)
        rep_fail = make_report({"freya": {"status": "failed", "cargo": make_side("ok"), "baseline": make_side("ok"), "head": make_side("failed", cold_wall_s=99.0, fallbacks=3, error="ice")}})
        regs_f, _ = bench.analyze_report_findings(rep_fail, 5.0)
        self.assertEqual([(r["metric"], r["severity"]) for r in regs_f], [("build", "failure")])
        self.assertTrue(bench._has_blocking_regressions(regs_f))

        # Baseline failed + head ok -> newly fixed (0 regressions)
        rep_fix = make_report({"freya": {"status": "failed", "cargo": make_side("ok"), "baseline": make_side("failed"), "head": make_side("ok", cold_wall_s=90.0)}})
        self.assertEqual(bench.analyze_report_findings(rep_fix, 5.0)[0], [])

    def test_precision_findings_cpu_steal_ir_gating_noise_floor_and_cg_timeout(self) -> None:
        rep = make_report(
            {
                "programs": {
                    "status": "ok", "toolchain": "nightly-2026-11-13",
                    "programs": [
                        # VM CPU steal (+12% wall, flat CPU & Ir) -> noisy only
                        {
                            "name": "nbody", "status": "ok", "identical_stdout": True,
                            "cargo": make_prog_side(runtime_cpu_median_s=0.20, cachegrind_ir=400_000_000),
                            "baseline": make_prog_side(runtime_median_s=0.20, runtime_samples_s=[0.20] * 7, runtime_cpu_median_s=0.20, runtime_cpu_samples_s=[0.200, 0.201, 0.199, 0.200, 0.200, 0.201, 0.200], cachegrind_ir=410_000_000),
                            "head": make_prog_side(runtime_median_s=0.224, runtime_samples_s=[0.224] * 7, runtime_cpu_median_s=0.201, runtime_cpu_samples_s=[0.201, 0.201, 0.200, 0.201, 0.201, 0.200, 0.201], cachegrind_ir=410_000_000),
                        },
                        # Deterministic Ir regression (+3% > 2%) -> real regression
                        {
                            "name": "sieve", "status": "ok", "identical_stdout": True,
                            "cargo": make_prog_side(runtime_cpu_median_s=0.20, cachegrind_ir=300_000_000),
                            "baseline": make_prog_side(runtime_cpu_median_s=0.20, runtime_cpu_samples_s=[0.20] * 7, cachegrind_ir=300_000_000),
                            "head": make_prog_side(runtime_median_s=0.203, runtime_cpu_median_s=0.203, runtime_cpu_samples_s=[0.203] * 7, cachegrind_ir=309_000_000),
                        },
                        # Head Cachegrind timeout while baseline completed -> regression
                        {
                            "name": "btrees", "status": "ok", "identical_stdout": True,
                            "cargo": make_prog_side(cachegrind_ir=800_000_000),
                            "baseline": make_prog_side(cachegrind_ir=810_000_000),
                            "head": make_prog_side(cachegrind_ir=None, cachegrind_error="cachegrind timeout after 300s"),
                        },
                    ],
                },
                "synbench": {
                    "status": "ok", "toolchain": "nightly-2026-11-13", "identical_stdout": True,
                    "cargo": make_side(warm_wall_s=0.018),
                    "baseline": make_side(warm_wall_s=0.0180),
                    "head": make_side(warm_wall_s=0.0194),  # +1.4 ms < 2.0 ms single-sample floor -> noise
                },
            },
            max_ir_regression_pct=2.0,
            abs_noise_floor_ms=2.0,
            precision_tools={"cachegrind": {"available": True, "version": "valgrind-3.22.0"}},
        )
        regs, noisy = bench.analyze_report_findings(rep, 5.0)
        self.assertEqual({r["metric"] for r in regs}, {"sieve instructions (Ir)", "btrees instructions (Ir)"})
        self.assertEqual({n["metric"] for n in noisy}, {"nbody runtime (wall)", "warm rebuild"})
        md = bench.render_markdown(rep)
        self.assertIn("Precision metrics:", md)
        self.assertIn("+12.0% (~)", md)
        self.assertNotIn("+12.0% :warning:", md)

    def test_merge_shards_multi_target_compare_tools_and_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            linux_core = make_report(
                {
                    "realworld": {"status": "ok", "toolchain": "nightly-2026-11-13", "identical_stdout": True, "cargo": make_side(), "baseline": make_side(runtime_median_s=1.0, runtime_samples_s=[1.0] * 7), "head": make_side(runtime_median_s=1.10, runtime_samples_s=[1.10] * 7), "cranelift": make_side("failed", error="clif crash")},
                    "top500": {"status": "ok", "top_n": 3, "shard": "1/2", "crates": [
                        {"rank": 1, "name": "serde", "version": "1.0.200", "status": "tested", "cargo": {"passed": True, "wall_s": 4.0}, "baseline": {"passed": False, "wall_s": 3.0, "fallbacks": 0}, "head": {"passed": True, "wall_s": 2.0, "fallbacks": 0}},
                        {"rank": 3, "name": "winapi", "version": "0.3.9", "status": "skipped_host", "cargo": {"passed": False, "wall_s": 0.5}, "baseline": None, "head": None},
                    ]},
                },
                compare=["cranelift"],
                comparison_tools={"cranelift": {"component": "rustc-codegen-cranelift-preview", "available": True}},
            )
            linux_shard2 = make_report({
                "top500": {"status": "ok", "top_n": 3, "shard": "2/2", "crates": [
                    {"rank": 2, "name": "tokio", "version": "1.40.0", "status": "tested", "cargo": {"passed": True, "wall_s": 10.0}, "baseline": {"passed": True, "wall_s": 5.0, "fallbacks": 0}, "head": {"passed": False, "wall_s": 5.2, "fallbacks": 0, "error": "boom"}},
                ]},
            })
            macos_core = make_report(
                {"synbench": {"status": "ok", "toolchain": "nightly-2026-11-13", "identical_stdout": True, "cargo": make_side(), "baseline": make_side(), "head": make_side(), "blaze": make_side("failed", error="blaze crash")}},
                target="aarch64-apple-darwin",
                compare=["blaze"],
                comparison_tools={"blaze": {"version": "blaze 0.20261202.1", "mode": "jit", "available": True}},
            )
            for fn, obj in (("a.json", linux_core), ("b.json", linux_shard2), ("c.json", macos_core)):
                (root / fn).write_text(json.dumps(obj), encoding="utf-8")

            # Merge via CLI with --fail-on-regression -> exit 2 (tokio failed + realworld +10% > 5%)
            out_json, out_md = root / "combined.json", root / "summary.md"
            with redirect_stdout(io.StringIO()):
                rc = bench.main(["--merge", str(root), "--max-regression", "5.0", "--fail-on-regression", "--json", str(out_json), "--markdown", str(out_md)])
            self.assertEqual(rc, 2)
            comb = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(set(comb["targets"].keys()), {"x86_64-unknown-linux-gnu", "aarch64-apple-darwin"})
            self.assertEqual(comb["config"]["compare"], ["cranelift", "blaze"])
            top_s = comb["targets"]["x86_64-unknown-linux-gnu"]["suites"]["top500"]["summary"]
            self.assertEqual((top_s["total_tested"], top_s["host_compatible"], len(top_s["newly_fixed"]), len(top_s["regressed"])), (3, 2, 1, 1))
            # Cranelift/Blaze failures never trigger regressions
            self.assertFalse(any("cranelift" in r["metric"].lower() or "blaze" in r["metric"].lower() for r in comb["regressions"]))
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("## Target: `aarch64-apple-darwin`", md)
            self.assertIn("Comparison compilers (informational):", md)

            # Re-merging at 15% recomputes pair runtime_stats to non-regression
            comb15 = bench.merge_reports([root / "a.json"], max_regression_pct=15.0)
            self.assertFalse(comb15["suites"]["realworld"]["runtime_stats"]["wall"]["is_regression"])


# ---------------------------------------------------------------------------
# 6. Core, external & top500 suites
# ---------------------------------------------------------------------------


class CoreAndExternalSuitesTests(unittest.TestCase):
    def test_programs_and_cargo_suites_compare_cachegrind_and_rebuild_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "bench" / "programs").mkdir(parents=True)
            (repo / "bench" / "programs" / "sieve.rs").write_text("fn main() {}\n", encoding="utf-8")
            proj = root / "realworld"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text('[package]\nname = "realworld"\nversion = "0.1.0"\n', encoding="utf-8")
            (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            bundle = make_bundle(root)
            blaze_bin = root / "fake-blaze"
            blaze_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(blaze_bin, 0o755)
            seed_home = root / "seed"
            (seed_home / ".blaze" / "store").mkdir(parents=True)
            cg_cfg = {"available": True, "bin": "/usr/bin/valgrind", "cache_sim_disabled": True, "timeout_s": 30}

            blaze_calls: list[list[str]] = []
            calls_by_cwd: dict[str, int] = {}

            def fake_run(cmd, cwd=None, env=None, **_kw):
                exe = Path(cmd[0]).name
                if cmd[0] == "/usr/bin/valgrind":
                    p = Path(next(a for a in cmd if a.startswith("--cachegrind-out-file=")).split("=", 1)[1])
                    p.write_text("events: Ir\nsummary: 100000000\n", encoding="utf-8")
                    return make_timed(wall=0.2)
                if exe == "fake-blaze":
                    blaze_calls.append(list(cmd))
                    if "--allow-unsafe-script=serde_derive" not in cmd and "realworld" in str(cwd):
                        return make_timed(rc=1, stderr="fix: --allow-unsafe-script=serde_derive")
                    out_bin = Path(cwd) / cmd[cmd.index("-o") + 1]
                    out_bin.write_bytes(b"BLAZE")
                    os.chmod(out_bin, 0o755)
                    return make_timed(wall=0.5)
                if "-o" in cmd:
                    out_bin = Path(cmd[cmd.index("-o") + 1])
                    out_bin.write_bytes(b"ELF")
                    os.chmod(out_bin, 0o755)
                    return make_timed(wall=0.3)
                if "build" in cmd and "--release" in cmd:
                    cname = Path(cwd).name
                    n = calls_by_cwd.get(cname, 0)
                    calls_by_cwd[cname] = n + 1
                    if cname == "proj-cranelift" and n == 1:
                        return make_timed(rc=101, stderr="cranelift warm ice")
                    tdir = Path(env["CARGO_TARGET_DIR"])
                    (tdir / "release").mkdir(parents=True, exist_ok=True)
                    out_bin = tdir / "release" / "realworld"
                    out_bin.write_bytes(b"ELF")
                    os.chmod(out_bin, 0o755)
                    return make_timed(wall=1.0)
                return make_timed(wall=0.1, stdout="WRONG\n" if cmd[0].endswith(".blaze") else "ok\n")

            with (
                patch.object(bench, "run_timed", side_effect=fake_run),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "is_cranelift_available", return_value=(True, None)),
                patch.object(bench, "stripped_size_bytes", return_value=500),
                patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")),
            ):
                pres = bench.run_programs_suite(repo, root / "w1", "nightly-2026-11-13", bundle, bundle, runtime_runs=2, compare=["cranelift", "blaze"], blaze_bin=blaze_bin, blaze_seed_home=seed_home, cachegrind=cg_cfg)
                cres = bench.run_cargo_project_suite("realworld", proj, root / "w2", "nightly-2026-11-13", bundle, bundle, binary_name="realworld", run_binary=True, runtime_runs=2, compare=["cranelift", "blaze"], blaze_bin=blaze_bin, blaze_seed_home=seed_home, cachegrind=cg_cfg)

            # Blaze mismatch & Cranelift warm rebuild failure must NOT fail core status!
            self.assertEqual(pres["programs"][0]["status"], "ok")
            self.assertEqual(pres["programs"][0]["head"]["cachegrind_ir"], 100_000_000)
            self.assertFalse(pres["programs"][0]["blaze"]["output_matches_cargo"])
            self.assertEqual(cres["status"], "ok")
            self.assertEqual(cres["cranelift"]["status"], "failed")
            self.assertTrue((cres["cranelift"]["error"] or "").startswith("warm rebuild failed:"))
            self.assertTrue(any("--allow-unsafe-script=serde_derive" in c for c in blaze_calls))
            self.assertEqual(cres["head"]["cachegrind_ir"], 100_000_000)

    def test_kernels_parse_interleaved_geomean_checksum_and_fallback_gates(self) -> None:
        ck, tm = bench.parse_kernels_output("sha256\tabcd\n", "sha256\t1000\t100\t120\n")
        self.assertEqual((ck["sha256"], tm["sha256"]["med_ns"]), ("abcd", 120))
        with self.assertRaises(ValueError):
            bench.parse_kernels_output("bad_no_tab\n", "")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kdir = root / "bench" / "kernels"
            (kdir / "src").mkdir(parents=True)
            (kdir / "Cargo.toml").write_text('[package]\nname = "kernels"\nversion = "0.0.0"\n', encoding="utf-8")
            (kdir / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
            (kdir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            bundle = make_bundle(root)

            def run_case(*, mismatch_head: bool = False, head_fb: bool = False) -> dict:
                def fake_run(cmd, **kw):
                    if kw.get("cwd") is not None and "build" in cmd:
                        tdir = Path(kw["env"]["CARGO_TARGET_DIR"])
                        exe = tdir / "release" / "kernels"
                        exe.parent.mkdir(parents=True, exist_ok=True)
                        exe.write_bytes(b"ELF")
                        os.chmod(exe, 0o755)
                        se = "forge: warning: the Forge backend cannot compile `sha2` yet (test): using LLVM for that crate\n" if (head_fb and tdir.name == "target-head") else ""
                        return make_timed(wall=2.0, stderr=se)
                    v = Path(cmd[0]).parent.parent.name.replace("target-", "")
                    so = "\n".join(f"{k}\t{'deadbeef' if (mismatch_head and v == 'head' and k == 'sha256') else f'{i:016x}'}" for i, k in enumerate(bench.KERNELS_EXPECTED_NAMES)) + "\n"
                    scale = 1.0 if v == "cargo" else (0.95 if v == "baseline" else 0.90)
                    se = "\n".join(f"{k}\t1000\t{int(49e6 * scale)}\t{int(50e6 * scale)}" for k in bench.KERNELS_EXPECTED_NAMES) + "\n"
                    return make_timed(wall=1.0, stdout=so, stderr=se)

                with patch.object(bench, "ensure_toolchain_installed", return_value=True), patch.object(bench.subprocess, "run"), patch.object(bench, "stripped_size_bytes", return_value=500), patch.object(bench, "run_timed", side_effect=fake_run):
                    return bench.run_kernels_suite(root, root / "work", "nightly-2026-11-13", bundle, bundle, runtime_runs=3)

            res_ok = run_case()
            self.assertEqual((res_ok["status"], res_ok["kernel_count"], res_ok["checksum_identical_count"]), ("ok", 20, 20))
            self.assertLess(res_ok["geomean_head_over_cargo"], 1.0)
            self.assertEqual(bench.analyze_report_findings(make_report({"kernels": res_ok}), 5.0)[0], [])

            res_ck = run_case(mismatch_head=True)
            self.assertEqual(res_ck["status"], "checksum_mismatch")
            regs_ck, _ = bench.analyze_report_findings(make_report({"kernels": res_ck}), 5.0)
            self.assertTrue(any(r["metric"] == "sha256 checksum" and r["severity"] == "failure" for r in regs_ck))

            res_fb = run_case(head_fb=True)
            res_fb["build"]["baseline"]["fallbacks"] = 1  # Still hard-fails on head!
            regs_fb, _ = bench.analyze_report_findings(make_report({"kernels": res_fb}), 5.0)
            self.assertTrue(any(r["metric"] == "LLVM fallbacks" and r["severity"] == "failure" for r in regs_fb))

    def test_ripgrep_typst_fixtures_wiring_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(len(list(bench.prepare_ripgrep_fixture(root).glob("shard_*.txt"))), 16)
            self.assertIn("#set page(height: auto", bench.prepare_typst_fixture(root).read_text(encoding="utf-8"))

            bundle = make_bundle(root, toolchains=("1.100.1",))
            seen_clones: list[tuple[str, str | None]] = []
            seen_suites: list[tuple[str, str]] = []

            def spy_cargo(name, _src, _w, tc, *_a, **_kw):
                seen_suites.append((name, tc))
                return {"status": "ok", "toolchain": tc, "identical_stdout": True, "cargo": make_side(output_matches_cargo=True), "baseline": make_side(output_matches_cargo=True), "head": make_side(output_matches_cargo=False)}

            out_json = root / "apps.json"
            with (
                patch.object(bench, "load_prebuilt_bundle", return_value=bundle),
                patch.object(bench, "clone_or_use_repo", side_effect=lambda u, _l, _d, **k: (seen_clones.append((u, k.get("ref"))) or (root, None))),
                patch.object(bench, "run_cargo_project_suite", side_effect=spy_cargo),
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
            ):
                rc = bench.main(["--only", "rust-apps", "--baseline-bin-dir", str(root), "--head-bin-dir", str(root), "--json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertEqual(seen_clones, [(bench.RIPGREP_REPO_URL, bench.DEFAULT_RIPGREP_REF), (bench.TYPST_REPO_URL, bench.DEFAULT_TYPST_REF)])
            self.assertEqual(seen_suites, [("ripgrep", "1.100.1"), ("typst", "1.100.1")])
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(any(r["suite"] == "typst" and r["metric"] == "stdout parity" and r["severity"] == "failure" for r in rep["regressions"]))

    def test_top500_whole_build_fallback_prefetch_alternation_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "top.json"
            cache.write_text(json.dumps([{"rank": i + 1, "name": f"c{i}", "version": "1.0.0"} for i in range(3)]), encoding="utf-8")
            b_bundle = make_bundle(root, name="forge-base")
            h_bundle = make_bundle(root, name="forge-head")
            resume = root / "resume.jsonl"
            calls: dict[str, list[str]] = {}

            def fake_run(cmd, cwd=None, **_kw):
                cname = Path(cwd).name
                calls.setdefault(cname, []).append(f"{Path(cmd[0]).name}:{cmd[2]}")
                se = "forge: warning: ABI mismatch: compiling everything with LLVM\n" if (cname == "c2-1.0.0" and Path(cmd[0]).name == "forge-head") else ""
                return make_timed(wall=0.2, stderr=se)

            with patch.object(bench, "run_timed", side_effect=fake_run):
                res = bench.run_top500_suite(root / "w1", "nightly-2026-11-13", b_bundle, h_bundle, top_n=3, cache_path=cache, resume_path=resume)
            self.assertEqual(calls["c0-1.0.0"], ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-base:build", "forge-head:build"])
            self.assertEqual(calls["c1-1.0.0"], ["cargo:generate-lockfile", "cargo:fetch", "cargo:build", "forge-head:build", "forge-base:build"])
            self.assertFalse(res["crates"][2]["head"]["passed"])
            self.assertTrue(res["crates"][2]["head"]["whole_build_fallback"])
            self.assertEqual(len(resume.read_text(encoding="utf-8").splitlines()), 3)

            # Time budget headroom guard stops after 1 crate when remaining < 5 * crate_timeout
            t_vals = iter([0.0, 0.5, 45.0])
            with patch.object(bench, "run_timed", side_effect=fake_run), patch.object(bench.time, "monotonic", side_effect=lambda: next(t_vals, 50.0)):
                part = bench.run_top500_suite(root / "w2", "nightly-2026-11-13", b_bundle, h_bundle, top_n=3, cache_path=cache, crate_timeout=20, time_budget_s=100)
            self.assertTrue(part["budget_exhausted"] and part["completed_crates"] == 1)


# ---------------------------------------------------------------------------
# 7. Shopify wasm32-wasip1 suite
# ---------------------------------------------------------------------------


class ShopifySuiteTests(unittest.TestCase):
    def test_shopify_dedup_cart_code_stats_runner_and_target_check(self) -> None:
        # Cart matches benchmarks/shopify-function/run.py directly
        self.assertIs(bench.make_shopify_cart, bench._SHOPIFY.make_cart)
        for n in (3, 50, 200):
            parsed = json.loads(bench.make_shopify_cart(n))
            self.assertEqual(len(parsed["cart"]["lines"]), n)

        with tempfile.TemporaryDirectory() as td:
            wasm = Path(td) / "fn.wasm"
            wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
            with patch.object(bench.shutil, "which", return_value=None):
                self.assertIsNone(bench.measure_wasm_code_stats(wasm))
            with (
                patch.object(bench.shutil, "which", return_value="/usr/bin/wasm-tools"),
                patch.object(bench.subprocess, "run", side_effect=[
                    subprocess.CompletedProcess([], 0, stdout="code | 0x10 - 0x1010 | 4096 bytes\n", stderr=""),
                    subprocess.CompletedProcess([], 0, stdout="(module\n  (func (;0;)\n    (local i32 v128)\n    local.get 0\n    i32.const 1\n  )\n)\n", stderr=""),
                ]),
            ):
                self.assertEqual(bench.measure_wasm_code_stats(wasm), {"code_bytes": 4096, "static_instrs": 2, "locals": 2})

            # Runner priority: function-runner, then wasmtime CLI, then unavailable
            fr_out = json.dumps({"output": {"discounts": [], "discountApplicationStrategy": "ALL"}, "instructions": 123456})
            with (
                patch.object(bench.shutil, "which", side_effect=lambda name, **_: "/bin/fr" if name == "function-runner" else None),
                patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=fr_out, stderr="")),
            ):
                r = bench.ShopifyWasmRunner()
                self.assertTrue(r.available and r.name == "function-runner")
                out_b, instr = r.run(wasm, "{}")
                self.assertEqual(json.loads(out_b), {"discounts": [], "discountApplicationStrategy": "ALL"})
                self.assertEqual(instr, 123456)

            orig_import = __import__
            no_wt_py = lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "wasmtime" else orig_import(name, *a, **k)
            with patch.object(bench.shutil, "which", return_value=None), patch("builtins.__import__", side_effect=no_wt_py):
                self.assertFalse(bench.ShopifyWasmRunner().available)

            # ensure_rust_target_installed: present vs read-only error
            sysroot = Path(td) / "sysroot"
            (sysroot / "lib" / "rustlib" / "wasm32-wasip1").mkdir(parents=True)
            with patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=f"{sysroot}\n", stderr="")):
                self.assertEqual(bench.ensure_rust_target_installed("nightly-2026-11-13", "wasm32-wasip1", {"PATH": "/usr/bin"}), (True, None))
            (sysroot / "lib" / "rustlib" / "wasm32-wasip1").rmdir()
            with patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=f"{sysroot}\n", stderr="")), patch.object(bench.os, "access", return_value=False):
                ok, err = bench.ensure_rust_target_installed("nightly-2026-11-13", "wasm32-wasip1", {"PATH": "/usr/bin"})
                self.assertFalse(ok)
                self.assertIn("read-only", err or "")

    def test_run_shopify_suite_success_mismatch_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "repo" / "benchmarks" / "shopify-function"
            (proj / "src").mkdir(parents=True)
            (proj / "Cargo.toml").write_text('[package]\nname = "shopify-function-bench"\nversion = "0.1.0"\n', encoding="utf-8")
            (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            b_bundle, h_bundle = make_bundle(root, name="forge-base"), make_bundle(root, name="forge-head")

            def make_fake_build(*, head_wfb: bool = False):
                def _fake(cmd, cwd=None, env=None, **_kw):
                    wasm = Path(env["CARGO_TARGET_DIR"]) / bench.SHOPIFY_TARGET / "release" / "shopify-function-bench.wasm"
                    wasm.parent.mkdir(parents=True, exist_ok=True)
                    wasm.write_bytes(b"\x00asm" + b"A" * 10000)
                    se = "forge: warning: mismatch: compiling everything with LLVM\n" if (head_wfb and Path(cmd[0]).name == "forge-head") else ""
                    return make_timed(wall=1.0, stderr=se)
                return _fake

            class FakeRunner:
                available, name = True, "python-wasmtime"
                def __init__(self, mismatch: bool = False): self.mismatch = mismatch
                def run(self, wp: Path, payload: str, **_kw):
                    n = len(json.loads(payload)["cart"]["lines"])
                    return (b'{"bad":1}' if (self.mismatch and "head" in str(wp) and n == 50) else f'{{"n":{n}}}'.encode()), n * 1000

            common = (
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "ensure_rust_target_installed", return_value=(True, None)),
                patch.object(bench, "measure_wasm_code_stats", return_value={"code_bytes": 8000, "static_instrs": 1200, "locals": 90}),
                patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")),
            )
            with common[0], common[1], common[2], common[3], patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner()), patch.object(bench, "run_timed", side_effect=make_fake_build()):
                res_ok = bench.run_shopify_suite(root / "repo", root / "w1", "nightly-2026-11-13", b_bundle, h_bundle, profiles=["Oz+LTO"])
            self.assertEqual((res_ok["status"], res_ok["profiles"][0]["head"]["exec_200"]), ("ok", 200_000))
            self.assertEqual((proj / "src" / "main.rs").read_text(encoding="utf-8"), "fn main() {}\n")

            with common[0], common[1], common[2], common[3], patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner(True)), patch.object(bench, "run_timed", side_effect=make_fake_build()):
                res_mm = bench.run_shopify_suite(root / "repo", root / "w2", "nightly-2026-11-13", b_bundle, h_bundle, profiles=["O3"])
            self.assertEqual(res_mm["status"], "output_mismatch")

            with common[0], common[1], common[2], common[3], patch.object(bench, "ShopifyWasmRunner", return_value=FakeRunner()), patch.object(bench, "run_timed", side_effect=make_fake_build(head_wfb=True)):
                res_fb = bench.run_shopify_suite(root / "repo", root / "w3", "nightly-2026-11-13", b_bundle, h_bundle, profiles=["O3"])
            self.assertEqual(res_fb["status"], "failed")
            self.assertTrue(res_fb["profiles"][0]["head"]["whole_build_fallback"])

    def test_shopify_strict_2pct_gates_limits_failed_gating_and_markdown(self) -> None:
        # +3% on all 5 deterministic metrics triggers 2% gate while +3% clean/incr timing does not
        rep_2pct = make_report({
            "shopify": {
                "status": "ok", "toolchain": "nightly-2026-11-13", "runner": "python-wasmtime",
                "profiles": [{
                    "profile": "O3+LTO", "status": "ok", "identical_json": True, "json_mismatches": [],
                    "cargo": make_shopify_side(), "baseline": make_shopify_side(),
                    "head": make_shopify_side(wasm_size_bytes=103_000, static_instrs=10_300, exec_3=41_200, exec_50=515_000, exec_200=2_060_000, clean_wall_s=2.06, incr_wall_s=0.412),
                }],
            }
        }, max_ir_regression_pct=2.0)
        regs, _ = bench.analyze_report_findings(rep_2pct, 5.0)
        self.assertEqual({r["metric"] for r in regs}, {"O3+LTO wasm size", "O3+LTO static instrs", "O3+LTO exec 3L", "O3+LTO exec 50L", "O3+LTO exec 200L"})
        md = bench.render_markdown(rep_2pct)
        self.assertIn("**Deterministic gate:** `2.0%`", md)

        # Hard-fail on Shopify production limits (256 KB / 11M) even with 0% delta vs baseline
        over_side = make_shopify_side(wasm_size_bytes=bench.SHOPIFY_SIZE_LIMIT + 1024, exec_200=bench.SHOPIFY_INSTR_LIMIT + 1000)
        rep_lim = make_report({
            "shopify": {"status": "ok", "profiles": [{"profile": "O3", "status": "ok", "cargo": make_shopify_side(), "baseline": over_side, "head": over_side}]}
        })
        regs_lim, _ = bench.analyze_report_findings(rep_lim, 5.0)
        self.assertEqual({(r["metric"], r["severity"]) for r in regs_lim}, {("O3 wasm size limit", "failure"), ("O3 exec 200L limit", "failure")})

        # Failed-build gating: never emit size/exec deltas when head build failed
        rep_fail = make_report({
            "shopify": {"status": "failed", "profiles": [
                {"profile": "O3", "status": "failed", "cargo": make_shopify_side("failed"), "baseline": make_shopify_side("failed"), "head": make_shopify_side("failed", wasm_size_bytes=200_000)},
                {"profile": "Oz", "status": "failed", "cargo": make_shopify_side(), "baseline": make_shopify_side(), "head": make_shopify_side("failed", wasm_size_bytes=200_000, error="trap")},
            ]}
        })
        regs_f, _ = bench.analyze_report_findings(rep_fail, 5.0)
        self.assertEqual({(r["metric"], r["severity"]) for r in regs_f}, {("O3 build (cargo + head failed)", "external_failure"), ("Oz build", "failure")})


# ---------------------------------------------------------------------------
# 8. Poquelin & worktree-stress suites
# ---------------------------------------------------------------------------


class PoquelinAndWorktreeStressTests(unittest.TestCase):
    def test_summarize_timed_runs_cpu_median_of_sums_and_failure_exclusion(self) -> None:
        # median(utime)+median(stime)=4.0, whereas median(utime_i+stime_i)=11.0
        runs = [
            {"returncode": 0, "timed_out": False, "wall_s": 5.0, "utime_s": 1.0, "stime_s": 10.0, "cpu_s": 11.0, "stdout": "", "stderr": ""},
            {"returncode": 0, "timed_out": False, "wall_s": 2.0, "utime_s": 2.0, "stime_s": 1.0, "cpu_s": 3.0, "stdout": "", "stderr": ""},
            {"returncode": 0, "timed_out": False, "wall_s": 6.0, "utime_s": 10.0, "stime_s": 2.0, "cpu_s": 12.0, "stdout": "", "stderr": ""},
        ]
        s = bench.summarize_timed_runs(runs)
        self.assertEqual((s["status"], s["wall_median_s"], s["cpu_median_s"]), ("ok", 5.0, 11.0))

        # Fast crash & whole-build fallback excluded from samples and mark scenario failed
        mixed = [make_timed(wall=1.0), make_timed(rc=1, wall=0.01, stderr="error: link failed"), make_timed(wall=1.4)]
        sm = bench.summarize_timed_runs(mixed)
        self.assertEqual((sm["status"], sm["runs_ok"], sm["runs_failed"], sm["wall_median_s"]), ("failed", 2, 1, 1.2))
        sw = bench.summarize_timed_runs([make_timed(stderr="forge: warning: mismatch: compiling everything with LLVM\n")], check_fallbacks=True)
        self.assertTrue(sw["status"] == "failed" and sw["whole_build_fallback"] and sw["wall_median_s"] is None)

    def test_poquelin_suite_end_to_end_fetch_error_findings_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "poquelin"
            (repo / "crates" / "poquelin" / "src").mkdir(parents=True)
            (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/poquelin"]\n', encoding="utf-8")
            (repo / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
            (repo / bench.POQUELIN_BODY_EDIT_REL_PATH).write_text(f"fn f() -> String {{ {bench.POQUELIN_BODY_EDIT_NEEDLE} }}\n", encoding="utf-8")
            (repo / bench.POQUELIN_IFACE_EDIT_REL_PATH).write_text(f"{bench.POQUELIN_IFACE_EDIT_NEEDLE}\n", encoding="utf-8")
            b_bundle = make_bundle(root, name="forge-base", toolchains=("1.100.1",))
            h_bundle = make_bundle(root, name="forge-head", toolchains=("1.100.1",))

            # Fetch error surfaces cleanly as status="error"
            with patch.object(bench, "ensure_toolchain_installed", return_value=True), patch.object(bench, "run_timed", return_value=make_timed(rc=1, stderr="network unreachable")):
                err_res = bench.run_poquelin_suite(root / "w-err", "1.100.1", b_bundle, h_bundle, poquelin_dir=str(repo))
            self.assertEqual(err_res["status"], "error")
            self.assertIn("network unreachable", err_res["error"])

            # End-to-end run: isolated FORGE_HOME, no CARGO_INCREMENTAL/CARGO_BUILD_BUILD_DIR, 2nd checkout fallback & store stats
            seen_homes: dict[str, set[str]] = {"baseline": set(), "head": set()}

            def fake_run(cmd, *, cwd=None, env=None, **_kw):
                self.assertNotIn("CARGO_INCREMENTAL", env)
                self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
                if "fetch" in cmd:
                    return make_timed(wall=0.05)
                exe = Path(cmd[0]).name
                lbl = "baseline" if exe == "forge-base" else ("head" if exe == "forge-head" else "cargo")
                if lbl != "cargo":
                    seen_homes[lbl].add(env["FORGE_HOME"])
                    Path(env["FORGE_STORE"]).mkdir(parents=True, exist_ok=True)
                    (Path(env["FORGE_STORE"]) / "a.obj").write_bytes(b"s" * 4096)
                tdir = Path(env["CARGO_TARGET_DIR"])
                (tdir / "debug").mkdir(parents=True, exist_ok=True)
                (tdir / "debug" / "lib.rlib").write_bytes(b"d" * 8192)
                if "--release" in cmd:
                    (tdir / "release").mkdir(parents=True, exist_ok=True)
                    for bname in bench.POQUELIN_RELEASE_BINARIES:
                        bp = tdir / "release" / bname
                        bp.write_bytes(b"\x7fELF" + b"a" * 20000)
                        os.chmod(bp, 0o755)
                    return make_timed(wall=5.0)
                body = (cwd / bench.POQUELIN_BODY_EDIT_REL_PATH).read_text(encoding="utf-8")
                se = ""
                wall = 1.0
                if cwd.name.endswith("-2"):
                    if "[wt-first-edit]" in body:
                        wall = 4.0 if lbl == "head" else 2.0
                    elif "[wt-second-edit]" in body:
                        wall = 1.0
                    elif lbl == "head":
                        se = "forge:   hit dep_a 4096 100 clone\nforge: warning: the Forge backend cannot compile `rquickjs` yet (C glue): using LLVM for that crate\n"
                return make_timed(wall=wall, stderr=se)

            with (
                patch.dict(os.environ, {"CARGO_INCREMENTAL": "0", "CARGO_BUILD_BUILD_DIR": "/poison"}),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "run_timed", side_effect=fake_run),
                patch.object(bench, "stripped_size_bytes", return_value=12000),
            ):
                res = bench.run_poquelin_suite(root / "w-ok", "1.100.1", b_bundle, h_bundle, poquelin_dir=str(repo), noop_runs=2, edit_runs=2, test_edit_runs=1)
            self.assertEqual(res["status"], "ok")
            self.assertNotEqual(seen_homes["baseline"], seen_homes["head"])
            self.assertEqual(res["head"]["fallbacks"], 1)
            self.assertEqual(res["head"]["first_vs_second_edit_ratio"], 4.0)
            self.assertEqual(res["head"]["scenarios"]["second-checkout"]["store_stats"]["hits_clone"], 1)

        # Findings, legacy 8-scenario compat & markdown
        ok_rep = make_report({"poquelin": {"status": "ok", "ref": bench.DEFAULT_POQUELIN_REF, "toolchain": "1.100.1", "cargo": make_poq_variant(1.5), "baseline": make_poq_variant(1.0), "head": make_poq_variant(1.0)}})
        self.assertEqual(bench.analyze_report_findings(ok_rep, 5.0)[0], [])
        self.assertIn("2nd checkout store (hits, clone/link/copy)", bench.render_markdown(ok_rep))

        legacy = copy.deepcopy(ok_rep)
        for k in ("cargo", "baseline", "head"):
            legacy["suites"]["poquelin"][k]["scenarios"].pop("edit-first-after-worktree")
            legacy["suites"]["poquelin"][k]["scenarios"].pop("edit-second-after-worktree")
        self.assertEqual(bench.analyze_report_findings(legacy, 5.0)[0], [])

        reg_rep = copy.deepcopy(ok_rep)
        reg_rep["suites"]["poquelin"]["head"] = make_poq_variant(1.0, extra_fb=2, web_sz=12_000_000)
        regs, _ = bench.analyze_report_findings(reg_rep, 5.0)
        self.assertTrue({"LLVM fallbacks", "poquelin-web binary size"} <= {r["metric"] for r in regs})

    def test_worktree_stress_suite_end_to_end_findings_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_bundle, h_bundle = make_bundle(root, name="forge-base"), make_bundle(root, name="forge-head")
            lock = threading.Lock()
            div_edits: dict[str, set[str]] = {"cargo": set(), "baseline": set(), "head": set()}
            wt_git_files: list[bool] = []

            def fake_run(cmd, *, cwd=None, env=None, on_spawn=None, **_kw):
                self.assertNotIn("CARGO_INCREMENTAL", env)
                self.assertNotIn("CARGO_BUILD_BUILD_DIR", env)
                if "fetch" in cmd:
                    (cwd / "Cargo.lock").write_text("# lock\n", encoding="utf-8")
                    return make_timed(wall=0.05)
                if on_spawn:
                    on_spawn(os.getpid())
                exe = Path(cmd[0]).name
                lbl = "baseline" if exe == "forge-base" else ("head" if exe == "forge-head" else "cargo")
                tdir = Path(env["CARGO_TARGET_DIR"])
                (tdir / "debug").mkdir(parents=True, exist_ok=True)
                art = tdir / "debug" / "libwt_engine.rlib"
                with lock:
                    wt_git_files.append((cwd / ".git").is_file())
                    if lbl != "cargo":
                        fstore = Path(env["FORGE_STORE"])
                        fstore.mkdir(parents=True, exist_ok=True)
                        blob = fstore / "dep.rlib"
                        if not blob.exists():
                            blob.write_bytes(b"s" * 65536)
                        if not art.exists():
                            os.link(blob, art) if lbl == "head" else shutil.copy2(blob, art)
                    else:
                        art.write_bytes(b"c" * 32768)
                txt = (cwd / bench.WORKTREE_STRESS_EDIT_REL_PATH).read_text(encoding="utf-8")
                if "wt-engine-body-div-" in txt:
                    with lock:
                        div_edits[lbl].add(txt)
                se = "forge:   hit wt_core 65536 300 hardlink\n" if lbl != "cargo" else ""
                return make_timed(wall=0.4, stderr=se)

            with (
                patch.dict(os.environ, {"CARGO_INCREMENTAL": "0", "CARGO_BUILD_BUILD_DIR": "/poison"}),
                patch.object(bench, "ensure_toolchain_installed", return_value=True),
                patch.object(bench, "run_timed", side_effect=fake_run),
            ):
                res = bench.run_worktree_stress_suite(root / "work", "nightly-2026-11-13", b_bundle, h_bundle, worktree_count=4)
            self.assertEqual(res["status"], "ok")
            self.assertTrue(wt_git_files and all(wt_git_files))
            for lbl in ("cargo", "baseline", "head"):
                self.assertEqual(len(div_edits[lbl]), 4)
            self.assertLess(
                res["head"]["scenarios"]["parallel-4wt-cold"]["disk"]["combined"]["allocated_bytes"],
                res["baseline"]["scenarios"]["parallel-4wt-cold"]["disk"]["combined"]["allocated_bytes"],
            )

        # Findings thresholds: big spikes -> regressions; moderate single-sample jitter -> noisy_deltas
        ok_rep = make_report({"worktree-stress": {"status": "ok", "fixture": "builtin-3crate", "toolchain": "nightly-2026-11-13", "config": {"worktree_count": 4}, "cargo": make_wts_variant(scale=1.8, is_forge=False), "baseline": make_wts_variant(), "head": make_wts_variant()}})
        self.assertEqual(bench.analyze_report_findings(ok_rep, 5.0)[0], [])
        self.assertIn("Store Restore Breakdown (`FORGE_VERBOSE=1`)", bench.render_markdown(ok_rep))

        reg_rep = copy.deepcopy(ok_rep)
        reg_rep["suites"]["worktree-stress"]["head"] = make_wts_variant(e1_wall=4.5, div_rss=1_100_000_000, cold_disk=700_000_000, extra_fb=1)
        regs, _ = bench.analyze_report_findings(reg_rep, 5.0)
        self.assertTrue({"edit-first-after-worktree (wall)", "parallel-4wt-divergent-edits (peak RSS)", "parallel-4wt-cold (combined disk)", "LLVM fallbacks"} <= {r["metric"] for r in regs})

        noisy_rep = copy.deepcopy(ok_rep)
        noisy_rep["suites"]["worktree-stress"]["head"]["scenarios"]["edit-first-after-worktree"].update({"wall_s": 1.65, "wall_median_s": 1.65})
        noisy_rep["suites"]["worktree-stress"]["head"]["scenarios"]["parallel-4wt-divergent-edits"]["peak_rss_bytes"] = 880_000_000
        n_regs, n_info = bench.analyze_report_findings(noisy_rep, 5.0)
        self.assertEqual(n_regs, [])
        self.assertEqual({n["metric"] for n in n_info}, {"edit-first-after-worktree (wall)", "parallel-4wt-divergent-edits (peak RSS)"})


if __name__ == "__main__":
    unittest.main()
