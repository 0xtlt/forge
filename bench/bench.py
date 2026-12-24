#!/usr/bin/env python3
"""Unified 3-way Forge benchmark runner: cargo (LLVM) vs forge <baseline> vs forge <head>.

Zero external dependencies (Python 3.10+ stdlib only).

Suites:
  - programs        : bench/programs/*.rs (-Copt-level=3 -Cpanic=abort)
  - kernels         : bench/kernels (20 O3 crypto/hash/SIMD/inflate/auto-vec kernels, 0 fallbacks, checksum parity)
  - synbench        : bench/compile/synbench (cold, warm, no-op, size, runtime, fallbacks)
  - realworld       : bench/realworld (cold, warm, no-op, size, runtime, fallbacks)
  - shopify         : benchmarks/shopify-function (wasm32-wasip1, profiles, size/gzip/instrs/exec/build)
  - laravel         : https://github.com/laravel/rust.git (stable toolchain)
  - freya           : https://github.com/marc2332/freya.git (CI=true, Skia tarball caching)
  - ripgrep         : https://github.com/BurntSushi/ripgrep.git (stable toolchain, CLI runtime + parity)
  - typst           : https://github.com/typst/typst.git (stable toolchain, SVG compile runtime + parity)
  - poquelin        : https://gitlab.com/akanoa-test/poquelin.git (multi-crate workflow suite)
  - worktree-stress : 4-worktree parallel cold/divergent-edits + first-edit-after-worktree (RSS/disk/store)
  - top500          : Top N crates from crates.io (sharded, resumable, rolling cleanup)

Key modes:
  - Local fast run : bench/bench.py --fast
  - Prebuild stage : bench/bench.py --build-only-to <dir> --ref <ref> --extra-toolchains 1.100.1
  - Sharded CI run : bench/bench.py --only top500 --shard 1/10 --baseline-bin-dir ... --head-bin-dir ...
  - Merge & report : bench/bench.py --merge <glob_or_dir> --markdown summary.md --json combined.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import glob
import gzip
import importlib.util
import itertools
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent


def _load_shopify_module() -> Any:
    """Load benchmarks/shopify-function/run.py from repo root or staged harness/."""
    run_py = ROOT / "benchmarks" / "shopify-function" / "run.py"
    spec = importlib.util.spec_from_file_location("_forge_shopify_run", run_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Shopify benchmark helper at {run_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SHOPIFY = _load_shopify_module()

ALL_SUITES = (
    "programs",
    "kernels",
    "synbench",
    "realworld",
    "shopify",
    "laravel",
    "freya",
    "ripgrep",
    "typst",
    "poquelin",
    "worktree-stress",
    "top500",
)
CARGO_PROJECT_SUITES = ("synbench", "realworld", "laravel", "freya", "ripgrep", "typst")
FAST_SUITES = ("programs", "kernels", "synbench", "realworld")
RUST_APPS_SUITES = ("ripgrep", "typst")
STABLE_TOOLCHAIN_SUITES = ("laravel", "freya", "ripgrep", "typst", "poquelin")
SUITE_ALIASES: dict[str, tuple[str, ...]] = {
    "all": ALL_SUITES,
    "core": FAST_SUITES,
    "external": ("laravel", "freya"),
    "rust-apps": RUST_APPS_SUITES,
}
KERNELS_EXPECTED_NAMES = (
    "sha256", "sha512", "sha1", "blake3", "memchr",
    "chacha20_rng_fill", "chacha20_cipher", "xxh3_64", "xxh3_128", "ahash",
    "crc32", "ed25519_mul", "inflate",
    "av_sum_u32", "av_fold_u32", "av_for_sum_u32", "av_max_u32",
    "av_min_u32", "av_sum_u8", "av_sum_u8_widen_u32",
)
ALL_COMPARE_COMPILERS = ("cranelift", "blaze")
DEFAULT_STABLE_TOOLCHAIN = "1.100.1"
DEFAULT_MAX_REGRESSION_PCT = 5.0
DEFAULT_MAX_IR_REGRESSION_PCT = 2.0
DEFAULT_ABS_NOISE_FLOOR_MS = 2.0
SIGNIFICANT_ABS_NOISE_FLOOR_MS = 0.25
DEFAULT_RUNTIME_RUNS = 7
DEFAULT_CACHEGRIND_TIMEOUT = 300
DEFAULT_SIGNIFICANCE_ALPHA = 0.05
DEFAULT_TOP_CRATES = 500
MAX_TOP_CRATES = 1000
DEFAULT_CRATE_TIMEOUT = 180
DEFAULT_FREYA_EXAMPLE = "component_button"
MAX_MARKDOWN_BYTES = 900 * 1024
CRATES_IO_USER_AGENT = "forge-bench/1.0 (https://github.com/0xtlt/forge)"

# Single source of truth from benchmarks/shopify-function/run.py
SHOPIFY_TARGET: str = _SHOPIFY.TARGET
SHOPIFY_SIZE_LIMIT: int = _SHOPIFY.SIZE_LIMIT
SHOPIFY_INSTR_LIMIT: int = _SHOPIFY.INSTR_LIMIT
SHOPIFY_CART_SIZES: tuple[int, ...] = tuple(_SHOPIFY.CART_SIZES)
SHOPIFY_PROFILES: dict[str, dict[str, str]] = _SHOPIFY.PROFILES
SHOPIFY_STD_PROFILES: dict[str, str] = _SHOPIFY.STD_PROFILES
DEFAULT_SHOPIFY_PROFILES: tuple[str, ...] = tuple(SHOPIFY_PROFILES.keys())
SHOPIFY_CONFIG: dict[str, Any] = _SHOPIFY.CONFIG
SHOPIFY_VENDORS: list[str] = _SHOPIFY.VENDORS
SHOPIFY_TAGS: list[str] = _SHOPIFY.TAGS
make_shopify_cart = _SHOPIFY.make_cart

LARAVEL_REPO_URL = "https://github.com/laravel/rust.git"
DEFAULT_LARAVEL_REF = "7ea488936809e5f708c9a137fec987337a674cbc"
FREYA_REPO_URL = "https://github.com/marc2332/freya.git"
DEFAULT_FREYA_REF = "062d979192a267a8693052f345eebc72e2748749"
RIPGREP_REPO_URL = "https://github.com/BurntSushi/ripgrep.git"
DEFAULT_RIPGREP_REF = "669cb4c755db20b26c3af3d923c042ae224c7496"
TYPST_REPO_URL = "https://github.com/typst/typst.git"
DEFAULT_TYPST_REF = "9dfd3a08500b7896045f907433cf7b4b02434fad"
POQUELIN_REPO_URL = "https://gitlab.com/akanoa-test/poquelin.git"
DEFAULT_POQUELIN_REF = "f77e1106c6f43aef44cd3d9749be36a02567660f"

POQUELIN_SCENARIOS = (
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
)
POQUELIN_RELEASE_BINARIES = ("poquelin-web", "poquelin-demo")
POQUELIN_BODY_EDIT_REL_PATH = "crates/poquelin/src/error.rs"
POQUELIN_BODY_EDIT_NEEDLE = 'format!("{what} is {size} {unit}, above the limit of {limit} {unit}")'
POQUELIN_IFACE_EDIT_REL_PATH = "crates/poquelin/src/maintenance.rs"
POQUELIN_IFACE_EDIT_NEEDLE = "pub const MAINTENANCE_LOCK: i64 = 0x706f_7175_656c_696e;"
DEFAULT_POQUELIN_NOOP_RUNS = 5
DEFAULT_POQUELIN_EDIT_RUNS = 3
DEFAULT_POQUELIN_TEST_EDIT_RUNS = 3

WORKTREE_STRESS_SCENARIOS = (
    "parallel-4wt-cold",
    "parallel-4wt-divergent-edits",
    "second-checkout",
    "edit-first-after-worktree",
    "edit-second-after-worktree",
)
DEFAULT_WORKTREE_STRESS_COUNT = 4
MAX_WORKTREE_STRESS_COUNT = 16
DEFAULT_WORKTREE_STRESS_CARGO_ARGS = ("build", "--workspace")
DEFAULT_RSS_SAMPLE_INTERVAL_S = 0.05
DEFAULT_RESOURCE_REGRESSION_FLOOR_BYTES = 16 * 1024 * 1024
WORKTREE_STRESS_WALL_REGRESSION_PCT = 20.0
WORKTREE_STRESS_WALL_NOISE_FLOOR_S = 0.25
WORKTREE_STRESS_RSS_REGRESSION_PCT = 20.0
WORKTREE_STRESS_RSS_FLOOR_BYTES = 64 * 1024 * 1024
WORKTREE_STRESS_EDIT_REL_PATH = "crates/wt-engine/src/lib.rs"
WORKTREE_STRESS_EDIT_NEEDLE = 'format!("wt-engine: {}", "wt-engine-body-base")'

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
GIT_REF_ALLOWED_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+~^-]{0,255}$")
FULL_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SAFE_MD_CODE_RE = re.compile(r"^[A-Za-z0-9._/@:+-]+$")
BLAZE_UNSAFE_SCRIPT_RE = re.compile(r"--allow-unsafe-script=([A-Za-z0-9._@-]+)")
CACHEGRIND_I_REFS_RE = re.compile(r"^==\d+==\s+I\s+refs:\s*([0-9,]+)\b", re.M)
FALLBACK_PATTERNS = (
    re.compile(
        r"^forge:\s+warning:\s+the Forge backend cannot compile `([^`]+)` yet \((.+)\)( in an earlier build)?:\s+(?:using LLVM for that crate|`[^`]+` is compiled with LLVM)",
        re.M,
    ),
    re.compile(
        r"^forge:\s+warning:\s+the Forge backend panicked on `([^`]+)` \((.+)\)( in an earlier build)?:\s+(?:using LLVM for that crate|`[^`]+` is compiled with LLVM)",
        re.M,
    ),
    re.compile(
        r"^forge:\s+warning:\s+the proc-macro `([^`]+)`, compiled by the Forge backend, (.+?)( in an earlier build)?:\s+(?:using LLVM for it|`[^`]+` and the host libraries it links are compiled with LLVM)",
        re.M,
    ),
    re.compile(
        r"^forge:\s+warning:.*?falling back to LLVM for `([^`]+)`(?:\s*\((.+)\))?( in an earlier build)?",
        re.M,
    ),
)
WHOLE_BUILD_FALLBACK_RE = re.compile(r"^forge:\s+warning:\s+(.+?):\s+compiling everything with LLVM", re.M)
FORGE_VERBOSE_LINE_RE = re.compile(r"^forge:\s+(hit|miss|cc-hit|cc-miss)\s+(\S+)\s+(\d+)\s+(\d+)(?:\s+(.*))?$", re.M)
FORGE_SUMMARY_LINE_RE = re.compile(
    r"^forge:\s+(\d+)\s+units?\s+from\s+the\s+store"
    r"(?:\s+\(([^;)]+);\s*([0-9.]+)\s*s\s+of\s+rustc\s+skipped\))?"
    r",\s+(\d+)\s+compiled\s+\((\d+)\s+added\s+to\s+the\s+store\)",
    re.M,
)
HUMAN_BYTES_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\b", re.I)
HUMAN_BYTES_SCALE = {
    "b": 1, "kb": 10**3, "kib": 1024, "mb": 10**6, "mib": 1024**2,
    "gb": 10**9, "gib": 1024**3, "tb": 10**12, "tib": 1024**4,
}
STORE_INT_KEYS = (
    "hits", "misses", "stored",
    "hits_clone", "hits_hardlink", "hits_copy", "hits_other",
    "hit_bytes_total", "hit_bytes_clone", "hit_bytes_hardlink", "hit_bytes_copy", "hit_bytes_other",
    "hit_rustc_ms_saved", "native_hits", "native_misses",
)


# ---------------------------------------------------------------------------
# General helpers: validation, paths, env, timing, cleanup
# ---------------------------------------------------------------------------


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def validate_git_ref(ref: str) -> str:
    """Strictly validate a git ref/tag/branch/SHA to prevent option/command injection."""
    if not isinstance(ref, str) or not ref:
        raise ValueError("git ref must be a non-empty string")
    if ref.startswith("-"):
        raise ValueError(f"invalid git ref (leading dash rejected): {ref!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in ref):
        raise ValueError(f"invalid git ref (control character rejected): {ref!r}")
    if not GIT_REF_ALLOWED_RE.match(ref):
        raise ValueError(f"invalid git ref (disallowed characters): {ref!r}")
    if ".." in ref or "//" in ref or "@{" in ref:
        raise ValueError(f"invalid git ref (forbidden sequence): {ref!r}")
    if ref.endswith((".", "/", ".lock")):
        raise ValueError(f"invalid git ref (forbidden suffix): {ref!r}")
    return ref


def validate_toolchain(tc: str) -> str:
    if not tc or tc.startswith("-") or not re.match(r"^[A-Za-z0-9._+-]{1,128}$", tc):
        raise ValueError(f"invalid toolchain name: {tc!r}")
    return tc


def _validate_finite_range(val: Any, name: str, lo: float, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"invalid {name} (must be finite): {val!r}")
    if val < lo or (hi is not None and val > hi):
        bound = f"{lo}..={hi}" if hi is not None else f">= {lo}"
        raise ValueError(f"invalid {name} (must be finite and {bound}): {val!r}")
    return float(val)


def _validate_int_range(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"invalid {name} (must be {lo}..={hi}): {val!r}")
    return val


def validate_max_regression_pct(val: float) -> float:
    return _validate_finite_range(val, "max_regression_pct", 0.0)


def validate_noise_floor_ms(val: float) -> float:
    return _validate_finite_range(val, "noise_floor_ms", 0.0)


def validate_cachegrind_mode(mode: str) -> str:
    val = (mode or "auto").strip().lower()
    if val not in ("auto", "on", "off"):
        raise ValueError(f"invalid cachegrind mode (expected auto, on, or off): {mode!r}")
    return val


def validate_top_crates(count: int) -> int:
    return _validate_int_range(count, "top_crates", 1, MAX_TOP_CRATES)


def validate_worktree_count(count: int) -> int:
    return _validate_int_range(count, "worktree count", 2, MAX_WORKTREE_STRESS_COUNT)


def validate_rss_sample_ms(val: float) -> float:
    return _validate_finite_range(val, "rss_sample_ms", 10.0, 5000.0)


def escape_md_cell(text: Any, *, max_len: int = 300) -> str:
    """Escape untrusted text for safe inclusion in a Markdown table cell."""
    if text is None:
        return ""
    s = re.sub(r"[\r\n]+", " ", strip_ansi(str(text))).strip()
    if max_len > 0 and len(s) > max_len:
        s = s[: max_len - 3] + "..."
    s = s.replace("\\", "\\\\")
    for ch in ("|", "[", "]", "<", ">", "`", "!"):
        s = s.replace(ch, f"\\{ch}")
    return s


def fmt_md_code(text: Any, *, max_len: int = 120) -> str:
    if text is None:
        return "-"
    s = strip_ansi(str(text)).strip()
    if not s:
        return "-"
    return f"`{s}`" if (len(s) <= max_len and SAFE_MD_CODE_RE.match(s)) else escape_md_cell(s, max_len=max_len)


def validate_suite_list(raw: str) -> list[str]:
    if not raw or raw.strip().lower() == "all":
        return list(ALL_SUITES)
    out: list[str] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s in SUITE_ALIASES:
            for c in SUITE_ALIASES[s]:
                if c not in out:
                    out.append(c)
        elif s in ALL_SUITES:
            if s not in out:
                out.append(s)
        else:
            raise ValueError(f"unknown suite {s!r}; valid suites: {', '.join(ALL_SUITES)}")
    if not out:
        raise ValueError("empty suite selection")
    return out


def validate_shopify_profiles(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return list(DEFAULT_SHOPIFY_PROFILES)
    valid_all = (*SHOPIFY_PROFILES.keys(), *SHOPIFY_STD_PROFILES.keys())
    out: list[str] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if p not in valid_all:
            raise ValueError(f"unknown Shopify profile {p!r}; valid profiles: {', '.join(valid_all)}")
        if p not in out:
            out.append(p)
    if not out:
        raise ValueError("empty Shopify profile selection")
    return out


def validate_compare_list(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    out: list[str] = []
    for part in raw.split(","):
        c = part.strip().lower()
        if not c:
            continue
        if c not in ALL_COMPARE_COMPILERS:
            raise ValueError(f"unknown comparison compiler {c!r}; valid: {', '.join(ALL_COMPARE_COMPILERS)}")
        if c not in out:
            out.append(c)
    return out


def parse_shard_spec(spec: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", spec)
    if not m:
        raise ValueError(f"invalid --shard {spec!r}; expected I/N (e.g. 1/10)")
    idx, total = int(m.group(1)), int(m.group(2))
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"invalid --shard {spec!r}; require 1 <= I <= N and N >= 1")
    return idx, total


def shard_items(items: list[Any], shard_index: int, shard_count: int) -> list[Any]:
    """Deterministically partition items into round-robin shards (1-indexed)."""
    if shard_count < 1 or shard_index < 1 or shard_index > shard_count:
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    return [item for i, item in enumerate(items) if (i % shard_count) == (shard_index - 1)]


def host_target_triple() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(machine, machine)
    suffix = {"darwin": "apple-darwin", "linux": "unknown-linux-gnu", "windows": "pc-windows-gnu"}.get(
        sys_name, f"unknown-{sys_name}"
    )
    return f"{arch}-{suffix}"


def plugin_filename(target: str | None = None) -> str:
    t = target or host_target_triple()
    if "apple-darwin" in t:
        return "librustc_codegen_forge.dylib"
    if "windows" in t:
        return "rustc_codegen_forge.dll"
    return "librustc_codegen_forge.so"


def parse_rust_toolchain_toml(repo_root: Path) -> str:
    tc_file = repo_root / "rust-toolchain.toml"
    if not tc_file.is_file():
        return "nightly"
    m = re.search(r'^\s*channel\s*=\s*"([^"]+)"', tc_file.read_text(encoding="utf-8", errors="replace"), re.M)
    return m.group(1).strip() if m else "nightly"


def clean_base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean subprocess environment with $HOME/.cargo/bin prepended to PATH."""
    env = dict(os.environ)
    for var in (
        "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_TARGET_DIR", "CARGO_BUILD_BUILD_DIR",
        "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTC_WRAPPER",
        "FORGE_BACKEND", "FORGE_HOME", "FORGE_STORE", "RUSTC_BOOTSTRAP",
        "CARGO_PROFILE_RELEASE_CODEGEN_BACKEND", "CARGO_PROFILE_DEV_CODEGEN_BACKEND",
    ):
        env.pop(var, None)
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != cargo_bin]
    env["PATH"] = os.pathsep.join([cargo_bin, *parts])
    env["CARGO_TERM_COLOR"] = "never"
    env["NO_COLOR"] = "1"
    if extra:
        env.update(extra)
    return env


def _resolve_cargo_tool(tool: str, env: dict[str, str] | None = None) -> str:
    candidate = Path.home() / ".cargo" / "bin" / tool
    if candidate.is_file():
        return str(candidate)
    return shutil.which(tool, path=(env or {}).get("PATH")) or tool


def _resolve_rustc_bin(env: dict[str, str]) -> str:
    return _resolve_cargo_tool("rustc", env)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            try:
                total += (Path(root) / fname).lstat().st_size
            except OSError:
                pass
    return total


def measure_disk_usage(paths: Path | list[Path] | tuple[Path, ...]) -> dict[str, int]:
    """Measure apparent bytes (st_size) and allocated blocks (st_blocks * 512), deduping hardlinks."""
    path_list = [paths] if isinstance(paths, Path) else list(paths)
    apparent = allocated = file_count = 0
    unique_inodes: set[tuple[int, int]] = set()

    def _account(p: Path) -> None:
        nonlocal apparent, allocated, file_count
        try:
            st = p.lstat()
        except OSError:
            return
        if stat.S_ISDIR(st.st_mode):
            return
        file_count += 1
        apparent += int(st.st_size)
        inode_key = (int(st.st_dev), int(st.st_ino))
        if inode_key not in unique_inodes:
            unique_inodes.add(inode_key)
            blocks = getattr(st, "st_blocks", None)
            allocated += int(blocks) * 512 if blocks is not None else int(st.st_size)

    for root_path in path_list:
        if not root_path.exists() and not root_path.is_symlink():
            continue
        if root_path.is_file() or root_path.is_symlink():
            _account(root_path)
            continue
        for dirpath, _dirnames, filenames in os.walk(root_path, followlinks=False):
            for fname in filenames:
                _account(Path(dirpath) / fname)

    return {
        "apparent_bytes": apparent,
        "allocated_bytes": allocated,
        "unique_inodes": len(unique_inodes),
        "files": file_count,
    }


def format_bytes(n: int | float | None) -> str:
    if n is None:
        return "-"
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(val) < 1024.0 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def cleanup_directory(path: Path) -> int:
    """Remove a directory tree safely (handling read-only entries) and return exact bytes freed."""
    if not path.exists():
        return 0
    freed = dir_size_bytes(path)

    def _on_error(func: Any, p: str, _exc: Any) -> None:
        try:
            os.chmod(p, stat.S_IRWXU)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_error)
    return freed


def run_timed(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    drain_timeout: float = 5.0,
    on_spawn: Any = None,
) -> dict[str, Any]:
    """Run a command in its own process group, measuring wall and per-child wait4 CPU time."""
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    if on_spawn is not None:
        try:
            on_spawn(proc.pid)
        except Exception:
            pass

    def _kill_group(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill() if sig == signal.SIGKILL else proc.terminate()
            except OSError:
                pass

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    drain_errors: list[BaseException] = []
    wait_state: dict[str, Any] = {}

    def _drain(stream: Any, sink: list[bytes]) -> None:
        if stream is None:
            return
        try:
            try:
                fd: int | None = stream.fileno()
            except (AttributeError, OSError, ValueError):
                fd = None
            if fd is not None:
                while chunk := os.read(fd, 65536):
                    sink.append(chunk)
            else:
                read_fn = getattr(stream, "read1", stream.read)
                while chunk := read_fn(65536):
                    sink.append(chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", errors="replace"))
        except (OSError, ValueError):
            pass
        except BaseException as exc:
            drain_errors.append(exc)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _wait4_child() -> None:
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
            wait_state["end_t"] = time.perf_counter()
            wait_state["rusage"] = rusage
            exit_rc = os.waitstatus_to_exitcode(status)
            wait_state["rc"] = exit_rc
            proc.returncode = exit_rc
        except ChildProcessError:
            wait_state["end_t"] = time.perf_counter()
            wait_state["rc"] = proc.returncode if proc.returncode is not None else -1
        except Exception as exc:
            wait_state["end_t"] = time.perf_counter()
            wait_state["exc"] = exc

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_wait = threading.Thread(target=_wait4_child, daemon=True)
    t_out.start()
    t_err.start()
    t_wait.start()

    try:
        t_wait.join(timeout=timeout)
        if t_wait.is_alive():
            timed_out = True
            _kill_group(signal.SIGTERM)
            t_wait.join(timeout=2.0)
            if t_wait.is_alive():
                _kill_group(signal.SIGKILL)
                t_wait.join(timeout=5.0)
    except BaseException:
        _kill_group(signal.SIGKILL)
        t_wait.join(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        raise

    t_out.join(timeout=drain_timeout)
    t_err.join(timeout=drain_timeout)
    if drain_errors:
        raise drain_errors[0]
    if "exc" in wait_state:
        raise wait_state["exc"]

    stdout = b"".join(list(out_chunks)).decode("utf-8", errors="replace")
    stderr = b"".join(list(err_chunks)).decode("utf-8", errors="replace")
    if timed_out:
        rc = 124
        stderr = f"{stderr}\n[timeout after {timeout}s]"
    else:
        rc = int(wait_state.get("rc", proc.returncode if proc.returncode is not None else 1))
    wall = max(0.0, (wait_state.get("end_t") or time.perf_counter()) - t0)
    ru = wait_state.get("rusage")
    utime = max(0.0, float(ru.ru_utime)) if ru is not None else 0.0
    stime = max(0.0, float(ru.ru_stime)) if ru is not None else 0.0
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall,
        "cpu_s": utime + stime,
        "utime_s": utime,
        "stime_s": stime,
        "stdout": stdout,
        "stderr": stderr,
    }


def _empty_fallback() -> dict[str, Any]:
    return {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []}


def parse_forge_fallbacks(output: str) -> dict[str, Any]:
    """Parse Forge stderr/output for LLVM fallback warnings."""
    clean = strip_ansi(output or "")
    seen: dict[str, dict[str, Any]] = {}
    for pattern in FALLBACK_PATTERNS:
        for m in pattern.finditer(clean):
            krate = m.group(1).strip()
            if krate not in seen:
                seen[krate] = {
                    "crate": krate,
                    "reason": (m.group(2) or "").strip(),
                    "earlier": bool(m.group(3)) if m.lastindex and m.lastindex >= 3 else False,
                }
    for m in re.finditer(r"^forge:\s+fallback\s+(\S+)\s+\d+\s+\d+\s+(.*)$", clean, re.M):
        krate = m.group(1).strip()
        if krate not in seen:
            seen[krate] = {"crate": krate, "reason": m.group(2).strip(), "earlier": False}

    whole_match = WHOLE_BUILD_FALLBACK_RE.search(clean)
    whole_build = bool(whole_match)
    crates = list(seen.values())
    return {
        "count": len(crates) or (1 if whole_build else 0),
        "whole_build_fallback": whole_build,
        "whole_build_reason": whole_match.group(1).strip() if whole_match else None,
        "crates": crates,
    }


def merge_fallback_details(details_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple parse_forge_fallbacks dicts, deduplicating crates by name."""
    seen: dict[str, dict[str, Any]] = {}
    whole_build = False
    whole_reason: str | None = None
    for det in details_list:
        if not isinstance(det, dict):
            continue
        if det.get("whole_build_fallback"):
            whole_build = True
            whole_reason = whole_reason or (str(det["whole_build_reason"]) if det.get("whole_build_reason") else None)
        for entry in det.get("crates") or ():
            if isinstance(entry, dict):
                krate = str(entry.get("crate") or "").strip()
                if krate and krate not in seen:
                    seen[krate] = dict(entry)
    crates = list(seen.values())
    return {
        "count": len(crates) or (1 if whole_build else 0),
        "whole_build_fallback": whole_build,
        "whole_build_reason": whole_reason,
        "crates": crates,
    }


def _parse_human_bytes(text: str) -> int:
    m = HUMAN_BYTES_RE.search(text or "")
    if not m:
        return 0
    return int(round(float(m.group(1)) * HUMAN_BYTES_SCALE.get(m.group(2).lower(), 1)))


def _classify_store_transfer(text: str) -> str:
    tokens = text.split()
    if "hardlink" in text or "hardlinked" in text or (tokens and tokens[0] == "link"):
        return "hardlink"
    if "clone" in text or "reflink" in text:
        return "clone"
    if "copy" in text or "copied" in text:
        return "copy"
    return "other"


def parse_forge_store_stats(output: str) -> dict[str, Any]:
    """Parse Forge store hit/miss and transfer-mode (clone/hardlink/copy) breakdown."""
    clean = strip_ansi(output or "")
    acc = {k: 0 for k in STORE_INT_KEYS}
    saw_verbose = False

    for m in FORGE_VERBOSE_LINE_RE.finditer(clean):
        saw_verbose = True
        kind, nbytes, ms, detail = m.group(1), int(m.group(3)), int(m.group(4)), (m.group(5) or "").strip().lower()
        if kind == "hit":
            mode = _classify_store_transfer(detail)
            acc["hits"] += 1
            acc["hit_bytes_total"] += nbytes
            acc["hit_rustc_ms_saved"] += ms
            acc[f"hits_{mode}"] += 1
            acc[f"hit_bytes_{mode}"] += nbytes
        elif kind == "miss":
            acc["misses"] += 1
            if detail.startswith("stored"):
                acc["stored"] += 1
        elif kind == "cc-hit":
            acc["native_hits"] += 1
        elif kind == "cc-miss":
            acc["native_misses"] += 1

    source = "verbose" if saw_verbose else "none"
    if not saw_verbose:
        for sm in FORGE_SUMMARY_LINE_RE.finditer(clean):
            source = "summary"
            s_hits = int(sm.group(1))
            s_paren = (sm.group(2) or "").lower()
            s_bytes = _parse_human_bytes(s_paren)
            acc["hits"] += s_hits
            acc["misses"] += int(sm.group(4))
            acc["stored"] += int(sm.group(5))
            acc["hit_bytes_total"] += s_bytes
            acc["hit_rustc_ms_saved"] += int(round((float(sm.group(3)) if sm.group(3) else 0.0) * 1000.0))
            if s_hits > 0:
                mode = _classify_store_transfer(s_paren)
                acc[f"hits_{mode}"] += s_hits
                acc[f"hit_bytes_{mode}"] += s_bytes

    total_units = acc["hits"] + acc["misses"]
    return {
        **acc,
        "hit_rate_pct": round(100.0 * acc["hits"] / total_units, 2) if total_units > 0 else None,
        "source": source,
    }


def merge_forge_store_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum multiple parse_forge_store_stats dicts across parallel workers/runs."""
    acc = {k: 0 for k in STORE_INT_KEYS}
    sources: set[str] = set()
    for st in stats_list:
        if not isinstance(st, dict):
            continue
        for k in STORE_INT_KEYS:
            acc[k] += int(st.get(k) or 0)
        if st.get("source") and st["source"] != "none":
            sources.add(str(st["source"]))
    total_units = acc["hits"] + acc["misses"]
    source = "verbose" if "verbose" in sources else ("summary" if "summary" in sources else "none")
    return {
        **acc,
        "hit_rate_pct": round(100.0 * acc["hits"] / total_units, 2) if total_units > 0 else None,
        "source": source,
    }


def _is_rustc_comm(comm: str) -> bool:
    return os.path.basename((comm or "").strip().strip("()")).lower() in ("rustc", "rustc.exe")


def _compute_tree_metrics(
    root_pids: set[int],
    proc_table: dict[int, tuple[int, int, int, str]],
) -> tuple[int, int, int]:
    """Return (total_rss, rustc_count, proc_count) for all descendants or pgid-peers of root_pids."""
    if not root_pids or not proc_table:
        return (0, 0, 0)
    children: dict[int, list[int]] = {}
    matched: set[int] = set()
    for pid, (ppid, pgid, _rss, _comm) in proc_table.items():
        children.setdefault(ppid, []).append(pid)
        if pid in root_pids or pgid in root_pids:
            matched.add(pid)
    queue = list(root_pids | matched)
    visited = set(queue)
    while queue:
        for child in children.get(queue.pop(), ()):
            if child not in visited:
                visited.add(child)
                queue.append(child)
            matched.add(child)
    live = [p for p in matched if p in proc_table]
    return (
        sum(max(0, proc_table[p][2]) for p in live),
        sum(1 for p in live if _is_rustc_comm(proc_table[p][3])),
        len(live),
    )


def _snapshot_linux_procfs(
    proc_root: Path = Path("/proc"),
    *,
    page_size: int | None = None,
) -> dict[int, tuple[int, int, int, str]]:
    if page_size is None:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            page_size = 4096
    table: dict[int, tuple[int, int, int, str]] = {}
    try:
        entries = list(os.scandir(proc_root))
    except OSError:
        return table
    for ent in entries:
        if not ent.name.isdigit():
            continue
        try:
            raw = (Path(ent.path) / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp, rp = raw.find("("), raw.rfind(")")
        if lp < 0 or rp <= lp:
            continue
        rest = raw[rp + 2 :].split()
        if len(rest) < 22:
            continue
        try:
            table[int(ent.name)] = (int(rest[1]), int(rest[2]), max(0, int(rest[21])) * page_size, raw[lp + 1 : rp])
        except ValueError:
            continue
    return table


def _parse_macos_ps_output(text: str) -> dict[int, tuple[int, int, int, str]]:
    table: dict[int, tuple[int, int, int, str]] = {}
    for line in (text or "").splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) < 5:
            continue
        try:
            table[int(parts[0])] = (int(parts[1]), int(parts[2]), max(0, int(parts[3])) * 1024, parts[4].strip())
        except ValueError:
            continue
    return table


def _snapshot_macos_ps() -> dict[int, tuple[int, int, int, str]]:
    try:
        res = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid=,rss=,comm="],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return _parse_macos_ps_output(res.stdout) if res.returncode == 0 else {}


class ProcessTreeSampler:
    """Background sampler for combined process-tree RSS and concurrent rustc count."""

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_RSS_SAMPLE_INTERVAL_S,
        snapshot_fn: Any = None,
        sampler_name: str | None = None,
    ) -> None:
        self._interval_s = max(0.01, float(interval_s))
        if snapshot_fn is not None:
            self._snapshot_fn, self._sampler_name = snapshot_fn, sampler_name or "custom"
        elif sys.platform.startswith("linux") and Path("/proc").is_dir():
            self._snapshot_fn, self._sampler_name = _snapshot_linux_procfs, "procfs"
        elif sys.platform == "darwin" or shutil.which("ps"):
            self._snapshot_fn, self._sampler_name = _snapshot_macos_ps, "ps"
        else:
            self._snapshot_fn, self._sampler_name = None, "none"
        self._lock = threading.Lock()
        self._root_pids: set[int] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss_bytes = self._peak_rustc = self._peak_procs = self._samples = 0

    def add_root_pid(self, pid: int) -> None:
        with self._lock:
            self._root_pids.add(int(pid))

    def sample_once(self) -> tuple[int, int, int]:
        if self._snapshot_fn is None:
            return (0, 0, 0)
        with self._lock:
            roots = set(self._root_pids)
        if not roots:
            return (0, 0, 0)
        try:
            table = self._snapshot_fn()
        except Exception:
            return (0, 0, 0)
        rss_bytes, rustc_cnt, proc_cnt = _compute_tree_metrics(roots, table)
        with self._lock:
            self._samples += 1
            self._peak_rss_bytes = max(self._peak_rss_bytes, rss_bytes)
            self._peak_rustc = max(self._peak_rustc, rustc_cnt)
            self._peak_procs = max(self._peak_procs, proc_cnt)
        return (rss_bytes, rustc_cnt, proc_cnt)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            self._stop_event.wait(self._interval_s)

    def start(self) -> ProcessTreeSampler:
        if self._snapshot_fn is not None and self._thread is None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="forge-rss-sampler", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._interval_s * 10.0))
            self._thread = None
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "peak_rss_bytes": self._peak_rss_bytes if self._samples > 0 else None,
                "peak_concurrent_rustc": self._peak_rustc,
                "peak_concurrent_procs": self._peak_procs,
                "rss_samples": self._samples,
                "rss_sampler": self._sampler_name,
            }

    def __enter__(self) -> ProcessTreeSampler:
        return self.start()

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()


def run_parallel_timed(
    specs: list[dict[str, Any]],
    *,
    timeout: int | None = None,
    sample_interval_s: float = DEFAULT_RSS_SAMPLE_INTERVAL_S,
    sampler: ProcessTreeSampler | None = None,
) -> dict[str, Any]:
    """Run multiple commands concurrently and measure batch wall time, CPU, and peak tree RSS."""
    if not specs:
        return {
            "wall_s": 0.0,
            "workers": [],
            "rss": {"peak_rss_bytes": None, "peak_concurrent_rustc": 0, "peak_concurrent_procs": 0, "rss_samples": 0, "rss_sampler": "none"},
        }
    active_sampler = sampler if sampler is not None else ProcessTreeSampler(interval_s=sample_interval_s)
    barrier = threading.Barrier(len(specs)) if len(specs) > 1 else None

    def _run_one(spec: dict[str, Any]) -> dict[str, Any]:
        if barrier is not None:
            try:
                barrier.wait(timeout=10.0)
            except threading.BrokenBarrierError:
                pass
        return run_timed(spec["cmd"], cwd=spec.get("cwd"), env=spec.get("env"), timeout=timeout, on_spawn=active_sampler.add_root_pid)

    active_sampler.start()
    t0 = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as pool:
            workers = [fut.result() for fut in [pool.submit(_run_one, spec) for spec in specs]]
    finally:
        batch_wall_s = max(0.0, time.perf_counter() - t0)
        rss_info = active_sampler.stop()
    return {"wall_s": batch_wall_s, "workers": workers, "rss": rss_info}


def extract_error_snippet(output: str, max_chars: int = 500) -> str:
    clean = strip_ansi(output or "").strip()
    if not clean:
        return ""
    lines = [ln.rstrip() for ln in clean.splitlines() if ln.strip()]
    priority = [
        ln for ln in lines
        if re.search(r"^(error(\[E\d+\])?:|forge:\s+(warning|error):|thread .* panicked|fatal:|FAILED:|\[timeout)", ln.strip(), re.I)
    ]
    joined = "; ".join((priority or lines)[-6:])
    return joined[: max_chars - 3] + "..." if len(joined) > max_chars else joined


def stripped_size_bytes(binary_path: Path, scratch_dir: Path) -> int | None:
    if not binary_path.is_file():
        return None
    strip_bin = shutil.which("strip")
    if not strip_bin:
        return None
    copy_path = scratch_dir / f"strip-{binary_path.name}-{time.time_ns()}"
    try:
        shutil.copy2(binary_path, copy_path)
        os.chmod(copy_path, 0o755)
        args = [strip_bin, "-x", str(copy_path)] if platform.system() == "Darwin" else [strip_bin, str(copy_path)]
        res = subprocess.run(args, capture_output=True)
        if res.returncode != 0:
            res = subprocess.run([strip_bin, str(copy_path)], capture_output=True)
        return copy_path.stat().st_size if (res.returncode == 0 and copy_path.is_file()) else None
    except OSError:
        return None
    finally:
        copy_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Git, toolchain, Blaze & Forge artifact management
# ---------------------------------------------------------------------------


def git_run(repo_root: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=check)


def detect_latest_semver_tag(repo_root: Path) -> str:
    for args in (["describe", "--tags", "--match", "v[0-9]*", "--abbrev=0"], ["describe", "--tags", "--abbrev=0"]):
        res = git_run(repo_root, args, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return validate_git_ref(res.stdout.strip())
    raise RuntimeError("unable to auto-detect latest git tag; pass --baseline <ref> explicitly")


def resolve_git_sha(repo_root: Path, ref: str) -> str:
    safe_ref = validate_git_ref(ref)
    res = git_run(repo_root, ["rev-parse", "--verify", "--end-of-options", f"{safe_ref}^{{commit}}"], check=False)
    if res.returncode == 0:
        return res.stdout.strip()
    if not safe_ref.startswith(("origin/", "refs/")):
        res_origin = git_run(
            repo_root, ["rev-parse", "--verify", "--end-of-options", f"origin/{safe_ref}^{{commit}}"], check=False
        )
        if res_origin.returncode == 0:
            return res_origin.stdout.strip()
    raise RuntimeError(f"cannot resolve git ref {safe_ref!r}: {res.stderr.strip()}")


def resolve_exact_tag(repo_root: Path, sha: str) -> str | None:
    res = git_run(repo_root, ["describe", "--tags", "--exact-match", sha], check=False)
    return res.stdout.strip() if (res.returncode == 0 and res.stdout.strip()) else None


def installed_toolchains(env: dict[str, str]) -> list[str]:
    res = subprocess.run(["rustup", "toolchain", "list"], env=env, capture_output=True, text=True)
    return [line.split()[0] for line in res.stdout.splitlines() if line.strip()] if res.returncode == 0 else []


def ensure_toolchain_installed(
    toolchain: str,
    env: dict[str, str],
    components: tuple[str, ...] = ("rustc-dev", "llvm-tools", "rust-src"),
) -> bool:
    safe_tc = validate_toolchain(toolchain)
    if any(t == safe_tc or t.startswith(safe_tc + "-") for t in installed_toolchains(env)):
        return True
    res = subprocess.run(
        ["rustup", "toolchain", "install", safe_tc, "--profile", "minimal", "--component", ",".join(components)],
        env=env, capture_output=True, text=True,
    )
    return res.returncode == 0


def ensure_rust_target_installed(toolchain: str, target: str, env: dict[str, str]) -> tuple[bool, str | None]:
    """Ensure a rustup compilation target (e.g. wasm32-wasip1) is installed for toolchain."""
    safe_tc = validate_toolchain(toolchain)
    if not target or target.startswith("-") or not re.match(r"^[A-Za-z0-9._-]+$", target):
        raise ValueError(f"invalid rust target: {target!r}")
    rustc_bin = _resolve_rustc_bin(env)
    sr = subprocess.run([rustc_bin, f"+{safe_tc}", "--print", "sysroot"], env=env, capture_output=True, text=True)
    if sr.returncode != 0 or not sr.stdout.strip():
        err = extract_error_snippet(sr.stderr or sr.stdout) or f"exit {sr.returncode}"
        return False, f"unable to resolve sysroot for toolchain {safe_tc}: {err}"
    rustlib_dir = Path(sr.stdout.strip()) / "lib" / "rustlib"
    if (rustlib_dir / target).is_dir():
        return True, None
    if rustlib_dir.exists() and not os.access(rustlib_dir, os.W_OK):
        return False, f"target {target} is not installed for toolchain {safe_tc} and sysroot {rustlib_dir} is read-only"
    rustup_bin = _resolve_cargo_tool("rustup", env)
    add_res = subprocess.run(
        [rustup_bin, "target", "add", "--toolchain", safe_tc, target], env=env, capture_output=True, text=True
    )
    if add_res.returncode != 0:
        err = extract_error_snippet(add_res.stderr or add_res.stdout) or f"exit {add_res.returncode}"
        return False, f"target {target} is not installed for toolchain {safe_tc} and `rustup target add` failed: {err}"
    return True, None


def probe_rustc_version(toolchain: str, env: dict[str, str]) -> str | None:
    safe_tc = validate_toolchain(toolchain)
    try:
        res = subprocess.run([_resolve_rustc_bin(env), f"+{safe_tc}", "--version"], env=env, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else None


def is_cranelift_available(toolchain: str, env: dict[str, str]) -> tuple[bool, str | None]:
    safe_tc = validate_toolchain(toolchain)
    try:
        sr = subprocess.run([_resolve_rustc_bin(env), f"+{safe_tc}", "--print", "sysroot"], env=env, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"unable to probe rustc sysroot for toolchain {safe_tc}: {exc}"
    if sr.returncode == 0 and sr.stdout.strip():
        rustlib = Path(sr.stdout.strip()) / "lib" / "rustlib"
        if rustlib.is_dir() and any(c.is_file() for c in rustlib.glob("*/codegen-backends/*cranelift*")):
            return True, None
    try:
        comp = subprocess.run(
            [_resolve_cargo_tool("rustup", env), "component", "list", "--toolchain", safe_tc, "--installed"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        if comp.returncode == 0 and any(ln.strip().startswith("rustc-codegen-cranelift") for ln in comp.stdout.splitlines()):
            return True, None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False, f"rustc-codegen-cranelift-preview component is not installed for toolchain {safe_tc}"


def resolve_blaze_bin(blaze_bin: str | None, env: dict[str, str]) -> Path | None:
    cand = Path(blaze_bin).expanduser() if blaze_bin else (Path(found) if (found := shutil.which("blaze", path=env.get("PATH"))) else None)
    return cand.resolve() if (cand and cand.is_file() and os.access(cand, os.X_OK)) else None


def probe_blaze_version(blaze_bin: Path, env: dict[str, str]) -> tuple[str | None, str | None]:
    try:
        res = subprocess.run([str(blaze_bin), "--version"], env=env, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"blaze --version failed: {exc}"
    if res.returncode != 0:
        snippet = extract_error_snippet((res.stderr or "") + "\n" + (res.stdout or ""))
        return None, f"blaze --version exited {res.returncode}{f': {snippet}' if snippet else ''}"
    lines = [ln.strip() for ln in (res.stdout or res.stderr).splitlines() if ln.strip()]
    return (lines[0] if lines else "blaze (unknown version)"), None


def extract_blaze_unsafe_script_flags(output: str) -> list[str]:
    return list(dict.fromkeys(f"--allow-unsafe-script={pkg}" for pkg in BLAZE_UNSAFE_SCRIPT_RE.findall(strip_ansi(output or ""))))


def blaze_subprocess_env(base_env: dict[str, str], isolated_home: Path) -> dict[str, str]:
    env = dict(base_env)
    env.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
    env.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
    env["HOME"] = str(isolated_home)
    env["BLAZE_HOME"] = str(isolated_home / ".blaze")
    return env


def _copy_blaze_bundled_toolchain(blaze_bin: Path, target_dot_blaze: Path) -> None:
    candidates = [blaze_bin.parent / "toolchain", blaze_bin.resolve().parent / "toolchain"]
    src_tc = next((c for c in candidates if c.is_dir()), None)
    if src_tc is None:
        return
    for dest in (target_dot_blaze / "toolchain", target_dot_blaze / "v2" / "toolchain"):
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_tc.iterdir():
            if item.is_file() and not (dest / item.name).exists():
                shutil.copy2(item, dest / item.name)


def _sync_blaze_dot_dir(src_dot: Path, dst_dot: Path, *, blaze_bin: Path | None = None) -> None:
    tc_src = src_dot / "toolchain"
    if tc_src.exists():
        os.symlink(tc_src.resolve(), dst_dot / "toolchain")
    elif blaze_bin is not None:
        _copy_blaze_bundled_toolchain(blaze_bin, dst_dot)
    for sub in ("store", "warm-toolchain", "v2"):
        if (src_dot / sub).is_dir():
            shutil.copytree(src_dot / sub, dst_dot / sub, symlinks=True)
    if (src_dot / "env-secret").is_file():
        shutil.copy2(src_dot / "env-secret", dst_dot / "env-secret")


def clone_blaze_isolated_home(seed_home: Path, dst_home: Path) -> Path:
    if dst_home.exists():
        cleanup_directory(dst_home)
    dst_dot = dst_home / ".blaze"
    dst_dot.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_home, 0o700)
    os.chmod(dst_dot, 0o700)
    if (seed_home / ".blaze").is_dir():
        _sync_blaze_dot_dir(seed_home / ".blaze", dst_dot)
    return dst_home


def prepare_blaze_seed_home(
    blaze_bin: Path, work_dir: Path, base_env: dict[str, str]
) -> tuple[Path | None, str | None, str | None]:
    version, v_err = probe_blaze_version(blaze_bin, base_env)
    if v_err is not None:
        return None, None, v_err
    seed_home = work_dir / "blaze-seed-home"
    seed_dot = seed_home / ".blaze"
    seed_dot.mkdir(parents=True, exist_ok=True)
    os.chmod(seed_home, 0o700)
    os.chmod(seed_dot, 0o700)

    raw_bh = base_env.get("BLAZE_HOME") or os.environ.get("BLAZE_HOME")
    candidates = ([Path(raw_bh).expanduser(), Path(raw_bh).expanduser() / ".blaze"] if raw_bh else []) + [Path.home() / ".blaze"]
    existing_dot = next((c for c in candidates if (c / "warm-toolchain").is_dir() and (c / "store").is_dir()), None)
    if existing_dot is not None:
        _sync_blaze_dot_dir(existing_dot, seed_dot, blaze_bin=blaze_bin)
        return seed_home, version, None

    _copy_blaze_bundled_toolchain(blaze_bin, seed_dot)
    for cand in candidates:
        clang_dir = cand / "toolchain" / "clang"
        if clang_dir.is_dir() and not (seed_dot / "toolchain" / "clang").exists():
            (seed_dot / "toolchain").mkdir(parents=True, exist_ok=True)
            os.symlink(clang_dir.resolve(), seed_dot / "toolchain" / "clang")
            break
    warm_res = run_timed([str(blaze_bin), "warm-toolchain"], env=blaze_subprocess_env(base_env, seed_home), timeout=300)
    if warm_res["returncode"] != 0:
        err = extract_error_snippet((warm_res["stderr"] or "") + "\n" + (warm_res["stdout"] or ""))
        rc = warm_res["returncode"]
        return None, version, f"blaze warm-toolchain failed: {err or f'exit {rc}'}"
    return seed_home, version, None


def build_forge_artifacts(
    repo_root: Path,
    ref: str,
    out_dir: Path,
    *,
    work_dir: Path,
    primary_toolchain: str | None = None,
    fallback_toolchain: str | None = None,
    extra_toolchains: list[str] | None = None,
) -> dict[str, Any]:
    """Build forge CLI + librustc_codegen_forge plugins for ref into out_dir and write manifest.json."""
    safe_ref = validate_git_ref(ref)
    sha = resolve_git_sha(repo_root, safe_ref)
    tag = resolve_exact_tag(repo_root, sha)
    target = host_target_triple()
    plugin_name = plugin_filename(target)
    exe_name = "forge.exe" if "windows" in target else "forge"

    out_dir = out_dir.resolve()
    bin_dir, backend_dir = out_dir / "bin", out_dir / "backend"
    bin_dir.mkdir(parents=True, exist_ok=True)
    backend_dir.mkdir(parents=True, exist_ok=True)

    wt_dir = work_dir / f"wt-{sha[:12]}-{time.time_ns()}"
    created_wt = safe_ref != "HEAD"
    src_dir = wt_dir if created_wt else repo_root
    if created_wt:
        git_run(repo_root, ["worktree", "add", "--detach", str(wt_dir), sha])

    try:
        if primary_toolchain:
            tc_primary = validate_toolchain(primary_toolchain)
        elif (src_dir / "rust-toolchain.toml").is_file():
            tc_primary = validate_toolchain(parse_rust_toolchain_toml(src_dir))
        else:
            tc_primary = validate_toolchain(fallback_toolchain or parse_rust_toolchain_toml(repo_root))

        all_tcs = list(dict.fromkeys([tc_primary, *(validate_toolchain(e.strip()) for e in (extra_toolchains or ()) if e.strip())]))
        target_root = work_dir / f"build-forge-{sha[:12]}"
        base_env = clean_base_env({"CARGO_INCREMENTAL": "0"})
        cargo_bin = _resolve_cargo_tool("cargo", base_env)
        plugins_map: dict[str, str] = {}

        for idx, tc in enumerate(all_tcs):
            is_primary = idx == 0
            tdir = target_root / ("primary" if is_primary else f"extra-{tc}")
            bdir = target_root / ("primary-build" if is_primary else f"extra-build-{tc}")
            tc_env = dict(base_env, CARGO_TARGET_DIR=str(tdir), CARGO_BUILD_BUILD_DIR=str(bdir))
            if not tc.startswith("nightly"):
                tc_env["RUSTC_BOOTSTRAP"] = "1"
            ensure_toolchain_installed(tc, tc_env)
            pkgs = ["-p", "forge-tool", "-p", "rustc_codegen_forge"] if is_primary else ["-p", "rustc_codegen_forge"]
            res = run_timed([cargo_bin, f"+{tc}", "build", "--release", "--locked", *pkgs], cwd=src_dir, env=tc_env)
            if res["returncode"] != 0:
                kind = "forge" if is_primary else "plugin for"
                raise RuntimeError(f"failed building {kind} ({safe_ref} / {tc}): {extract_error_snippet(res['stderr'] or res['stdout'], 1200)}")
            if is_primary:
                built_forge = tdir / "release" / exe_name
                if not built_forge.is_file():
                    raise RuntimeError(f"missing built forge binary in {tdir / 'release'}")
                shutil.copy2(built_forge, bin_dir / exe_name)
                os.chmod(bin_dir / exe_name, 0o755)
            built_plugin = tdir / "release" / plugin_name
            if not built_plugin.is_file():
                raise RuntimeError(f"missing built plugin {built_plugin}")
            tc_dir = backend_dir / tc
            tc_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_plugin, tc_dir / plugin_name)
            os.chmod(tc_dir / plugin_name, 0o644)
            plugins_map[tc] = str(Path("backend") / tc / plugin_name)

        rustc_bin = _resolve_rustc_bin(base_env)
        tc_versions: dict[str, str] = {}
        for tc in all_tcs:
            rv = subprocess.run([rustc_bin, f"+{tc}", "-V"], env=base_env, capture_output=True, text=True)
            tc_versions[tc] = rv.stdout.strip() if rv.returncode == 0 else tc

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "ref": safe_ref,
            "label": tag or safe_ref,
            "git_sha": sha,
            "tag": tag,
            "target": target,
            "primary_toolchain": tc_primary,
            "toolchains": all_tcs,
            "toolchain_versions": tc_versions,
            "forge_bin": str(Path("bin") / exe_name),
            "plugins": plugins_map,
            "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if created_wt:
            git_run(repo_root, ["worktree", "remove", "--force", str(wt_dir)], check=False)
            if wt_dir.exists():
                cleanup_directory(wt_dir)


def load_prebuilt_bundle(bin_dir: Path) -> dict[str, Any]:
    """Load a prebuilt forge directory produced by --build-only-to."""
    bin_dir = bin_dir.resolve()
    manifest_path = bin_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        target = host_target_triple()
        exe_name = "forge.exe" if "windows" in target else "forge"
        p_name = plugin_filename(target)
        plugins: dict[str, str] = {}
        backend_dir = bin_dir / "backend"
        if backend_dir.is_dir():
            for child in sorted(backend_dir.iterdir()):
                if child.is_dir() and (child / p_name).is_file():
                    plugins[child.name] = str(Path("backend") / child.name / p_name)
                elif child.is_file() and child.name == p_name:
                    plugins["default"] = str(Path("backend") / p_name)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "ref": bin_dir.name,
            "label": bin_dir.name,
            "git_sha": "unknown",
            "tag": None,
            "target": target,
            "primary_toolchain": next(iter(plugins.keys()), "nightly"),
            "toolchains": list(plugins.keys()),
            "toolchain_versions": {},
            "forge_bin": str(Path("bin") / exe_name),
            "plugins": plugins,
        }
    forge_path = bin_dir / manifest["forge_bin"]
    if not forge_path.is_file():
        raise FileNotFoundError(f"forge binary not found in prebuilt dir: {forge_path}")
    resolved_plugins = {
        tc: bin_dir / rel for tc, rel in manifest.get("plugins", {}).items() if (bin_dir / rel).is_file()
    }
    return {"dir": bin_dir, "manifest": manifest, "forge_bin": forge_path, "plugins": resolved_plugins}


def resolve_plugin_for_tc(bundle: dict[str, Any], toolchain: str) -> Path | None:
    """Resolve the plugin for an exact toolchain match (no prefix matching)."""
    plugins: dict[str, Path] = bundle.get("plugins", {})
    return plugins.get(toolchain) or plugins.get("default")


# ---------------------------------------------------------------------------
# Statistical analysis & deterministic instruction count (Cachegrind Ir)
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_samples(samples: list[float]) -> dict[str, Any] | None:
    clean = [float(x) for x in samples if x is not None and math.isfinite(float(x))]
    if not clean:
        return None
    s = sorted(clean)
    med, q1, q3 = _percentile(s, 0.50), _percentile(s, 0.25), _percentile(s, 0.75)
    mad = statistics.median([abs(x - med) for x in s])
    return {
        "n": len(s),
        "median_s": round(med, 6),
        "min_s": round(s[0], 6),
        "max_s": round(s[-1], 6),
        "q1_s": round(q1, 6),
        "q3_s": round(q3, 6),
        "iqr_s": round(max(0.0, q3 - q1), 6),
        "mad_s": round(mad, 6),
        "samples_s": [round(x, 6) for x in clean],
    }


def _average_ranks(values: list[float]) -> tuple[list[float], list[int]]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks, tie_sizes, i, n = [0.0] * len(values), [], 0, len(indexed)
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def mann_whitney_u_pvalue(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test (exact DP/permutation for small N, normal approx otherwise)."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    ranks, tie_sizes = _average_ranks([float(x) for x in xs] + [float(y) for y in ys])
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u_min = min(u1, n1 * n2 - u1)
    n_tot = n1 + n2

    if not tie_sizes and n_tot <= 24:
        max_u = n1 * n2
        dp = [[0] * (max_u + 1) for _ in range(n1 + 1)]
        dp[0][0] = 1
        for pos in range(n_tot):
            for k in range(min(n1, pos + 1), 0, -1):
                shift = pos - (k - 1)
                if shift <= max_u:
                    prev_row, cur_row = dp[k - 1], dp[k]
                    for u in range(max_u - shift + 1):
                        if prev_row[u]:
                            cur_row[u + shift] += prev_row[u]
        tail = sum(dp[n1][: int(round(u_min)) + 1])
        return float(u1), float(min(1.0, (2.0 * tail) / math.comb(n_tot, n1)))

    total_combos = math.comb(n_tot, n1)
    if total_combos <= 20000:
        mu_r1 = n1 * (n_tot + 1) / 2.0
        obs_dev = abs(r1 - mu_r1)
        extreme = sum(1 for comb in itertools.combinations(ranks, n1) if abs(sum(comb) - mu_r1) >= obs_dev - 1e-12)
        return float(u1), min(1.0, extreme / total_combos)

    tie_term = sum(t * t * t - t for t in tie_sizes)
    var = (n1 * n2 / 12.0) * ((n_tot + 1) - (tie_term / (n_tot * (n_tot - 1)) if n_tot > 1 else 0.0))
    if var <= 0.0:
        return float(u1), 1.0
    z = max(0.0, abs(u1 - n1 * n2 / 2.0) - 0.5) / math.sqrt(var)
    return float(u1), float(min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0)))))


def wilcoxon_signed_rank_pvalue(diffs: list[float]) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test (exact DP incl. ties for m <= 20, normal approx otherwise)."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-15]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    ranks, tie_sizes = _average_ranks([abs(d) for d in nz])
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    total_rank = m * (m + 1) / 2.0
    w_min = min(w_plus, total_rank - w_plus)

    if m <= 20:
        ranks2 = [int(round(2.0 * r)) for r in ranks]
        max_w2 = sum(ranks2)
        dp = [0] * (max_w2 + 1)
        dp[0] = 1
        for r2 in ranks2:
            for w2 in range(max_w2, r2 - 1, -1):
                dp[w2] += dp[w2 - r2]
        tail = sum(dp[: int(round(2.0 * w_min)) + 1])
        return float(w_plus), float(min(1.0, (2.0 * tail) / float(1 << m)))

    var = (m * (m + 1) * (2 * m + 1) - 0.5 * sum(t * t * t - t for t in tie_sizes)) / 24.0
    if var <= 0.0:
        return float(w_plus), 1.0
    z = max(0.0, abs(w_plus - total_rank / 2.0) - 0.5) / math.sqrt(var)
    return float(w_plus), float(min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0)))))


def compare_timing_samples(
    base_samples: list[float],
    head_samples: list[float],
    *,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
    alpha: float = DEFAULT_SIGNIFICANCE_ALPHA,
) -> dict[str, Any] | None:
    """Compare interleaved baseline vs head timing samples with MWU + paired Wilcoxon gating."""
    b_sum, h_sum = summarize_samples(base_samples), summarize_samples(head_samples)
    if not b_sum or not h_sum:
        return None
    b_clean = [float(x) for x in base_samples if x is not None and math.isfinite(float(x))]
    h_clean = [float(x) for x in head_samples if x is not None and math.isfinite(float(x))]
    b_med, h_med = float(statistics.median(b_clean)), float(statistics.median(h_clean))
    delta_pct = pct_delta(h_med, b_med)
    abs_delta_s = h_med - b_med
    iqr_separated = h_sum["q1_s"] > b_sum["q3_s"]

    mwu_p = wilcoxon_p = paired_median_delta_pct = min_paired_delta_pct = None
    slower_rounds = faster_rounds = total_pairs = 0
    statistically_significant: bool | None = None

    if len(b_clean) >= 3 and len(h_clean) >= 3:
        _, mwu_p = mann_whitney_u_pvalue(b_clean, h_clean)
        if len(b_clean) == len(h_clean):
            total_pairs = len(b_clean)
            slower_rounds = sum(1 for b, h in zip(b_clean, h_clean) if h > b)
            faster_rounds = sum(1 for b, h in zip(b_clean, h_clean) if h < b)
            ratios = [h / b for b, h in zip(b_clean, h_clean) if b > 0.0 and h > 0.0]
            if ratios:
                paired_median_delta_pct = (statistics.median(ratios) - 1.0) * 100.0
                min_paired_delta_pct = (min(ratios) - 1.0) * 100.0
                _, wilcoxon_p = wilcoxon_signed_rank_pvalue([math.log(r) for r in ratios])

        paired_above = paired_median_delta_pct is not None and paired_median_delta_pct > max_regression_pct
        mwu_sig = mwu_p is not None and mwu_p <= alpha and (iqr_separated or paired_above or total_pairs == 0)
        wilcoxon_sig = wilcoxon_p is not None and wilcoxon_p <= alpha and paired_above
        min_mwu_p = min(1.0, 2.0 / float(math.comb(len(b_clean) + len(h_clean), len(b_clean))))
        min_wilcoxon_p = min(1.0, 2.0 / float(1 << total_pairs)) if total_pairs > 0 else 1.0
        if min_mwu_p > alpha and min_wilcoxon_p > alpha:
            statistically_significant = bool(min(h_clean) > max(b_clean) and (total_pairs == 0 or slower_rounds == total_pairs))
        else:
            statistically_significant = bool(mwu_sig or wilcoxon_sig)

    above_threshold = delta_pct is not None and delta_pct > max_regression_pct
    effective_noise_floor_s = (
        min(abs_noise_floor_s, SIGNIFICANT_ABS_NOISE_FLOOR_MS / 1000.0)
        if statistically_significant is True
        else abs_noise_floor_s
    )
    above_noise_floor = abs_delta_s >= effective_noise_floor_s
    is_regression = bool(above_threshold and above_noise_floor and statistically_significant is not False)

    filter_reason: str | None = None
    if above_threshold and not is_regression:
        if statistically_significant is False:
            parts = [
                *([] if mwu_p is None else [f"MWU p={mwu_p:.3f}"]),
                *([] if wilcoxon_p is None else [f"Wilcoxon p={wilcoxon_p:.3f}"]),
                *([] if not total_pairs else [f"slower {slower_rounds}/{total_pairs} rounds"]),
                *([] if iqr_separated else ["overlapping IQR"]),
            ]
            filter_reason = "statistically insignificant (" + ", ".join(parts) + ")"
        elif not above_noise_floor:
            eff_ms = effective_noise_floor_s * 1000.0
            floor_lbl = f"{eff_ms:.1f}" if eff_ms >= 1.0 or eff_ms == 0.0 else f"{eff_ms:.2f}"
            filter_reason = f"abs delta +{abs_delta_s * 1000:.2f} ms < {floor_lbl} ms noise floor"

    return {
        "n_base": len(b_clean),
        "n_head": len(h_clean),
        "base_median_s": round(b_med, 6),
        "head_median_s": round(h_med, 6),
        "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
        "abs_delta_s": round(abs_delta_s, 6),
        "paired_median_delta_pct": round(paired_median_delta_pct, 2) if paired_median_delta_pct is not None else None,
        "min_paired_delta_pct": round(min_paired_delta_pct, 2) if min_paired_delta_pct is not None else None,
        "slower_rounds": slower_rounds,
        "faster_rounds": faster_rounds,
        "total_pairs": total_pairs,
        "mwu_p": round(mwu_p, 6) if mwu_p is not None else None,
        "wilcoxon_p": round(wilcoxon_p, 6) if wilcoxon_p is not None else None,
        "iqr_separated": iqr_separated,
        "above_threshold": above_threshold,
        "above_noise_floor": above_noise_floor,
        "effective_noise_floor_s": round(effective_noise_floor_s, 6),
        "statistically_significant": statistically_significant,
        "is_regression": is_regression,
        "filter_reason": filter_reason,
    }


def is_linux_x86_64() -> bool:
    return platform.system().lower() == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def detect_cachegrind(
    env: dict[str, str], *, mode: str = "auto", timeout_s: int = DEFAULT_CACHEGRIND_TIMEOUT
) -> dict[str, Any]:
    mode = validate_cachegrind_mode(mode)
    base = {"available": False, "mode": mode, "bin": None, "version": None, "cache_sim_disabled": False, "timeout_s": timeout_s}
    if mode == "off":
        return {**base, "reason": "disabled via --cachegrind=off"}
    if mode == "auto" and not is_linux_x86_64():
        return {**base, "reason": f"cachegrind auto-enabled on Linux x86-64 only (host={platform.system()}/{platform.machine()})"}
    vg_bin = shutil.which("valgrind", path=env.get("PATH"))
    if not vg_bin:
        return {**base, "reason": "valgrind not found on PATH"}
    version: str | None = None
    try:
        v_res = subprocess.run([vg_bin, "--version"], env=env, capture_output=True, text=True, timeout=10, check=False)
        v_txt = (v_res.stdout or v_res.stderr or "").strip()
        if v_res.returncode == 0 and v_txt:
            version = v_txt.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        h_res = subprocess.run([vg_bin, "--tool=cachegrind", "--help"], env=env, capture_output=True, text=True, timeout=10, check=False)
        help_text = (h_res.stdout or "") + "\n" + (h_res.stderr or "")
        if h_res.returncode != 0 and "cachegrind" not in help_text.lower():
            return {**base, "bin": vg_bin, "version": version, "reason": extract_error_snippet(help_text) or "valgrind cachegrind probe failed"}
        cache_sim_disabled = "--cache-sim" in help_text
    except (OSError, subprocess.SubprocessError) as exc:
        return {**base, "bin": vg_bin, "version": version, "reason": str(exc)}
    return {
        "available": True, "mode": mode, "bin": vg_bin, "version": version,
        "cache_sim_disabled": cache_sim_disabled, "timeout_s": max(1, int(timeout_s)), "reason": None,
    }


def parse_cachegrind_ir(out_text: str | None = None, stderr_text: str | None = None) -> int | None:
    if out_text:
        ir_idx: int | None = None
        summary_vals: list[str] | None = None
        for line in out_text.splitlines():
            s = line.strip()
            if s.startswith("events:"):
                events = s[len("events:") :].strip().split()
                if "Ir" in events:
                    ir_idx = events.index("Ir")
            elif s.startswith("summary:"):
                vals = s[len("summary:") :].strip().split()
                if vals:
                    summary_vals = vals
        if summary_vals:
            idx = ir_idx if ir_idx is not None else 0
            if 0 <= idx < len(summary_vals) and (raw := summary_vals[idx].replace(",", "")).isdigit():
                return int(raw)
    if stderr_text and (m := CACHEGRIND_I_REFS_RE.search(stderr_text)):
        if (raw := m.group(1).replace(",", "")).isdigit():
            return int(raw)
    return None


def measure_cachegrind_ir(
    binary_path: Path,
    args: list[str],
    cachegrind_cfg: dict[str, Any],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not cachegrind_cfg or not cachegrind_cfg.get("available") or not cachegrind_cfg.get("bin"):
        return {"ir": None, "wall_s": None, "error": "cachegrind unavailable"}
    timeout_s = int(cachegrind_cfg.get("timeout_s") or DEFAULT_CACHEGRIND_TIMEOUT)
    fd, tmp_name = tempfile.mkstemp(prefix="forge-cg-", suffix=".out")
    os.close(fd)
    out_file = Path(tmp_name)
    try:
        cmd = [str(cachegrind_cfg["bin"]), "--tool=cachegrind"]
        if cachegrind_cfg.get("cache_sim_disabled"):
            cmd.append("--cache-sim=no")
        cmd.extend(["--branch-sim=no", f"--cachegrind-out-file={out_file}", "--", str(binary_path), *args])
        res = run_timed(cmd, cwd=cwd, env=env, timeout=timeout_s)
        wall = round(res["wall_s"], 4)
        if res.get("timed_out"):
            return {"ir": None, "wall_s": wall, "error": f"cachegrind timeout after {timeout_s}s"}
        if res["returncode"] != 0:
            return {"ir": None, "wall_s": wall, "error": f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"}
        out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.is_file() else ""
        ir_val = parse_cachegrind_ir(out_text, res.get("stderr"))
        return {"ir": ir_val, "wall_s": wall, "error": None if ir_val is not None else "failed to parse Ir from cachegrind output"}
    finally:
        with contextlib.suppress(OSError):
            out_file.unlink(missing_ok=True)


def measure_cachegrind_ir_batch(
    tasks: list[tuple[Any, Path, list[str], Path | None, dict[str, str] | None]],
    cachegrind_cfg: dict[str, Any] | None,
    *,
    max_workers: int | None = None,
) -> dict[Any, dict[str, Any]]:
    if not tasks or not cachegrind_cfg or not cachegrind_cfg.get("available"):
        return {}
    workers = max_workers or min(max(1, os.cpu_count() or 2), 4, len(tasks))

    def _safe_run(bin_path: Path, args: list[str], cwd: Path | None, env: dict[str, str] | None) -> dict[str, Any]:
        try:
            return measure_cachegrind_ir(bin_path, args, cachegrind_cfg, cwd=cwd, env=env)
        except Exception as exc:
            return {"ir": None, "wall_s": None, "error": f"{type(exc).__name__}: {exc}"}

    if workers <= 1:
        return {key: _safe_run(bin_path, args, cwd, env) for key, bin_path, args, cwd, env in tasks}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_safe_run, bin_path, args, cwd, env): key for key, bin_path, args, cwd, env in tasks}
        return {futs[fut]: fut.result() for fut in concurrent.futures.as_completed(futs)}


# ---------------------------------------------------------------------------
# Interleaved runtime measurement & shared 3-way suite helpers
# ---------------------------------------------------------------------------


def interleaved_runtime(
    binaries: dict[str, Path],
    args: list[str],
    *,
    runs: int = 5,
    warmup: int = 0,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    per_label_env: dict[str, dict[str, str]] | None = None,
    per_label_args: dict[str, list[str]] | None = None,
    core_labels: tuple[str, ...] | None = None,
    check_stdout: bool = True,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run binaries in rotating interleaved rounds collecting wall + wait4 CPU distributions."""
    labels = list(binaries.keys())
    wall_samples: dict[str, list[float]] = {k: [] for k in labels}
    cpu_samples: dict[str, list[float]] = {k: [] for k in labels}
    outputs: dict[str, str | None] = {k: None for k in labels}
    errors: dict[str, str | None] = {k: None for k in labels}
    n_warmup = max(0, int(warmup))

    for round_i in range(n_warmup + runs):
        is_warmup = round_i < n_warmup
        rot = round_i if is_warmup else (round_i - n_warmup)
        order = (labels[rot % len(labels) :] + labels[: rot % len(labels)]) if labels else []
        for label in order:
            if errors[label] is not None:
                continue
            l_env = (per_label_env or {}).get(label, env)
            l_args = (per_label_args or {}).get(label, args)
            res = run_timed([str(binaries[label]), *l_args], cwd=cwd, env=l_env, timeout=timeout)
            if res["returncode"] != 0:
                errors[label] = f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"
                continue
            if is_warmup:
                continue
            wall_samples[label].append(res["wall_s"])
            if res.get("cpu_s") is not None:
                cpu_samples[label].append(float(res["cpu_s"]))
            if check_stdout:
                if outputs[label] is None:
                    outputs[label] = res["stdout"]
                elif outputs[label] != res["stdout"]:
                    errors[label] = "non-deterministic stdout across runs"

    per_label: dict[str, Any] = {}
    ref_out = outputs.get("cargo")
    check_labels = set(core_labels) if core_labels is not None else set(labels)
    all_identical = True
    for label in labels:
        ws, cs = wall_samples[label], cpu_samples[label]
        w_sum, c_sum = summarize_samples(ws), summarize_samples(cs)
        if check_stdout:
            out_matches: bool | None = ref_out is not None and outputs[label] is not None and outputs[label] == ref_out
            if label in check_labels and (not out_matches or errors[label] is not None):
                all_identical = False
        else:
            out_matches = None
            if label in check_labels and errors[label] is not None:
                all_identical = False
        per_label[label] = {
            "median_s": statistics.median(ws) if ws else None,
            "min_s": min(ws) if ws else None,
            "iqr_s": w_sum["iqr_s"] if w_sum else None,
            "mad_s": w_sum["mad_s"] if w_sum else None,
            "samples_s": [round(x, 6) for x in ws],
            "cpu_median_s": statistics.median(cs) if cs else None,
            "cpu_min_s": min(cs) if cs else None,
            "cpu_iqr_s": c_sum["iqr_s"] if c_sum else None,
            "cpu_mad_s": c_sum["mad_s"] if c_sum else None,
            "cpu_samples_s": [round(x, 6) for x in cs],
            "output_matches_cargo": out_matches,
            "error": errors[label],
        }
    return {"identical_stdout": all_identical, "runs": per_label}


def _resolve_forge_variants(
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    base_env: dict[str, str],
) -> tuple[list[tuple[str, list[str], Path | None]], str, str | None]:
    """Resolve plugins, ensure toolchain installed, and build the 3-way (cargo/baseline/head) variant list."""
    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return [], "", f"missing Forge plugin for toolchain {toolchain}"
    if not ensure_toolchain_installed(toolchain, base_env):
        return [], "", f"toolchain {toolchain} is not installed and could not be installed"
    cargo_bin = _resolve_cargo_tool("cargo", base_env)
    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]
    return variants, cargo_bin, None


def _prepare_variant_env(
    base_env: dict[str, str],
    tdir: Path,
    *,
    bdir: Path | None = None,
    fhome: Path | None = None,
    fstore: Path | None = None,
    plugin: Path | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(base_env)
    env["CARGO_TARGET_DIR"] = str(tdir)
    if bdir is not None:
        env["CARGO_BUILD_BUILD_DIR"] = str(bdir)
    else:
        env.pop("CARGO_BUILD_BUILD_DIR", None)
    if fhome is not None:
        fhome.mkdir(parents=True, exist_ok=True)
        os.chmod(fhome, 0o700)
        env["FORGE_HOME"] = str(fhome)
    if fstore is not None:
        env["FORGE_STORE"] = str(fstore)
    if plugin is not None:
        env["FORGE_BACKEND"] = str(plugin)
    if extra:
        env.update(extra)
    return env


def _copy_with_lock(src_dir: Path, dst_dir: Path, shared_lock: Path | None) -> None:
    copy_project_tree(src_dir, dst_dir, ignore_names=(".git",), ignore_root_only=("target",))
    if shared_lock and not (dst_dir / "Cargo.lock").is_file():
        shutil.copy2(shared_lock, dst_dir / "Cargo.lock")


def _prefetch_cargo_project(
    src_dir: Path,
    suite_work: Path,
    cargo_bin: str,
    toolchain: str,
    base_env: dict[str, str],
    *,
    locked: bool = False,
    timeout: int | None = None,
    require_ok: bool = False,
) -> tuple[Path | None, Path, str | None]:
    fetch_copy = suite_work / "fetch-copy"
    copy_project_tree(src_dir, fetch_copy, ignore_names=(".git",), ignore_root_only=("target",))
    args = [cargo_bin, f"+{toolchain}", "fetch", "-q"]
    if locked and (fetch_copy / "Cargo.lock").is_file():
        args.append("--locked")
    if require_ok:
        res = run_timed(args, cwd=fetch_copy, env=base_env, timeout=timeout)
        if res.get("returncode") != 0 or res.get("timed_out"):
            cleanup_directory(fetch_copy)
            msg = (res.get("stderr") or res.get("stdout") or "").strip()[:300]
            return None, fetch_copy, f"cargo fetch failed (returncode={res.get('returncode')}, timed_out={res.get('timed_out')}): {msg}"
    else:
        subprocess.run(args, cwd=fetch_copy, env=base_env, capture_output=True)
    shared_lock = fetch_copy / "Cargo.lock" if (fetch_copy / "Cargo.lock").is_file() else None
    return shared_lock, fetch_copy, None


def _inspect_build_run(
    res: dict[str, Any],
    *,
    is_forge: bool,
    step_label: str = "",
    artifact_ok: bool = True,
    missing_msg: str = "",
    combined_err: bool = False,
) -> tuple[bool, dict[str, Any], str | None]:
    """Evaluate a build run for non-zero exit, whole-build LLVM fallback, or missing artifact."""
    fb = parse_forge_fallbacks(res["stderr"]) if is_forge else _empty_fallback()
    whole_fb = bool(fb.get("whole_build_fallback"))
    ok = res["returncode"] == 0 and not whole_fb and artifact_ok
    prefix = f"{step_label} " if step_label else ""
    err: str | None = None
    if res["returncode"] != 0:
        raw = ((res["stderr"] or "") + "\n" + (res["stdout"] or "")) if combined_err else (res["stderr"] or res["stdout"])
        err = f"{prefix}failed: {extract_error_snippet(raw)}" if prefix else extract_error_snippet(raw)
    elif whole_fb:
        reason = fb.get("whole_build_reason") or "compiling everything with LLVM"
        err = f"{prefix}whole-build LLVM fallback: {reason}"
    elif not artifact_ok:
        err = missing_msg or "expected build artifact not produced"
    return ok, fb, err


def _skipped_program_entry(reason: str) -> dict[str, Any]:
    return {
        "status": "skipped", "compiled": False,
        "compile_wall_s": None, "compile_cpu_s": None, "binary_size_bytes": None, "error": reason,
    }


def _skipped_cargo_entry(reason: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "cold_wall_s": None, "cold_cpu_s": None,
        "warm_wall_s": None, "warm_cpu_s": None,
        "noop_wall_s": None, "noop_cpu_s": None,
        "binary_size_bytes": None, "stripped_size_bytes": None,
        "fallbacks": 0, "whole_build_fallback": False, "fallback_details": _empty_fallback(),
        "error": reason,
    }


def _attach_runtime_metrics(
    entry: dict[str, Any], run_info: dict[str, Any], *, prefix: str = "runtime_", include_match: bool = True
) -> None:
    entry[f"{prefix}median_s"] = run_info.get("median_s")
    for key in ("min_s", "iqr_s", "mad_s", "cpu_median_s", "cpu_min_s", "cpu_iqr_s", "cpu_mad_s"):
        if run_info.get(key) is not None:
            entry[f"{prefix}{key}"] = run_info[key]
    for key in ("samples_s", "cpu_samples_s"):
        if run_info.get(key):
            entry[f"{prefix}{key}"] = run_info[key]
    entry[f"{prefix}error"] = run_info.get("error")
    if include_match:
        entry["output_matches_cargo"] = run_info.get("output_matches_cargo", False)


def _compute_pair_stats(
    base_entry: dict[str, Any] | None,
    head_entry: dict[str, Any] | None,
    *,
    prefix: str = "runtime_",
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> dict[str, Any] | None:
    if not base_entry or not head_entry:
        return None
    out: dict[str, Any] = {}
    for stat_key, sample_key in (("wall", f"{prefix}samples_s"), ("cpu", f"{prefix}cpu_samples_s")):
        bs, hs = base_entry.get(sample_key), head_entry.get(sample_key)
        if bs and hs:
            cmp = compare_timing_samples(bs, hs, max_regression_pct=max_regression_pct, abs_noise_floor_s=abs_noise_floor_s)
            if cmp:
                out[stat_key] = cmp
    return out or None


# ---------------------------------------------------------------------------
# Suite 1: programs (bench/programs/*.rs)
# ---------------------------------------------------------------------------


def run_programs_suite(
    repo_root: Path,
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    runtime_runs: int = DEFAULT_RUNTIME_RUNS,
    compare: list[str] | tuple[str, ...] = (),
    blaze_bin: Path | None = None,
    blaze_seed_home: Path | None = None,
    blaze_error: str | None = None,
    cachegrind: dict[str, Any] | None = None,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> dict[str, Any]:
    programs_dir = repo_root / "bench" / "programs"
    if not programs_dir.is_dir():
        return {"status": "skipped", "reason": f"missing {programs_dir}", "programs": []}
    base_plugin, head_plugin = resolve_plugin_for_tc(baseline, toolchain), resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {"status": "skipped", "reason": f"missing Forge plugin for toolchain {toolchain}", "programs": []}

    compare_list = [c for c in compare if c in ALL_COMPARE_COMPILERS]
    env = clean_base_env()
    rustc_bin = _resolve_rustc_bin(env)
    clif_ok, clif_err = is_cranelift_available(toolchain, env) if "cranelift" in compare_list else (False, None)

    out_dir = work_dir / "programs"
    out_dir.mkdir(parents=True, exist_ok=True)
    blaze_env: dict[str, str] | None = None
    blaze_skip_reason = blaze_error
    if "blaze" in compare_list:
        if blaze_bin is not None and blaze_seed_home is not None:
            blaze_env = blaze_subprocess_env(env, clone_blaze_isolated_home(blaze_seed_home, out_dir / "blaze-home"))
        else:
            blaze_skip_reason = blaze_skip_reason or "blaze binary unavailable"

    rows: list[dict[str, Any]] = []
    all_labels = ["cargo", "baseline", "head", *compare_list]
    cg_tasks: list[tuple[tuple[int, str], Path, list[str], Path | None, dict[str, str] | None]] = []
    cg_enabled = bool(cachegrind and cachegrind.get("available"))
    warmup_rounds = 1 if runtime_runs >= 3 else 0

    for src in sorted(programs_dir.glob("*.rs")):
        name = src.stem
        compiled: dict[str, dict[str, Any]] = {}
        bins: dict[str, Path] = {}
        per_label_env: dict[str, dict[str, str]] = {}

        rustc_variants: list[tuple[str, str | None, bool]] = [
            ("cargo", None, False),
            ("baseline", str(base_plugin), False),
            ("head", str(head_plugin), False),
        ]
        if "cranelift" in compare_list:
            if clif_ok:
                rustc_variants.append(("cranelift", "cranelift", True))
            else:
                compiled["cranelift"] = _skipped_program_entry(clif_err or "cranelift unavailable")

        for label, backend, include_status in rustc_variants:
            out_bin = out_dir / f"{name}.{label}"
            cmd = [rustc_bin, f"+{toolchain}", "-Copt-level=3", "-Cpanic=abort", "-Cdebuginfo=0"]
            if backend is not None:
                cmd.append(f"-Zcodegen-backend={backend}")
            cmd.extend([str(src), "-o", str(out_bin)])
            c_env = dict(env, RUSTC_BOOTSTRAP="1") if (backend is not None and not toolchain.startswith("nightly")) else dict(env)
            res = run_timed(cmd, env=c_env, timeout=180)
            ok = res["returncode"] == 0 and out_bin.is_file()
            entry: dict[str, Any] = {
                **({"status": "ok" if ok else "failed"} if include_status else {}),
                "compiled": ok,
                "compile_wall_s": round(res["wall_s"], 4),
                "compile_cpu_s": round(res["cpu_s"], 4),
                "binary_size_bytes": out_bin.stat().st_size if ok else None,
                "error": None if ok else extract_error_snippet(res["stderr"] or res["stdout"]),
            }
            compiled[label] = entry
            if ok:
                bins[label] = out_bin

        if "blaze" in compare_list:
            if blaze_bin is None or blaze_env is None:
                compiled["blaze"] = _skipped_program_entry(blaze_skip_reason or "blaze unavailable")
            else:
                pkg_dir = out_dir / f"blaze-pkg-{name}"
                (pkg_dir / "src").mkdir(parents=True, exist_ok=True)
                pkg_name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
                pkg_name = f"p_{pkg_name}" if (not pkg_name or pkg_name[0].isdigit()) else pkg_name
                (pkg_dir / "Cargo.toml").write_text(
                    f'[package]\nname = "{pkg_name}"\nversion = "0.1.0"\nedition = "2021"\n\n[workspace]\n', encoding="utf-8"
                )
                shutil.copy2(src, pkg_dir / "src" / "main.rs")
                out_rel = f"{name}.blaze"
                out_bin = pkg_dir / out_rel
                res = run_timed([str(blaze_bin), "build", "--allow-unsafe", "-o", out_rel], cwd=pkg_dir, env=blaze_env, timeout=180)
                ok = res["returncode"] == 0 and out_bin.is_file()
                compiled["blaze"] = {
                    "status": "ok" if ok else "failed",
                    "compiled": ok,
                    "compile_wall_s": round(res["wall_s"], 4),
                    "compile_cpu_s": round(res["cpu_s"], 4),
                    "binary_size_bytes": out_bin.stat().st_size if ok else None,
                    "error": None if ok else extract_error_snippet((res["stderr"] or "") + "\n" + (res["stdout"] or "")),
                }
                if ok:
                    bins["blaze"] = out_bin
                    per_label_env["blaze"] = blaze_env

        rt_result = (
            interleaved_runtime(
                bins, [], runs=runtime_runs, warmup=warmup_rounds, env=env,
                per_label_env=per_label_env or None,
                core_labels=("cargo", "baseline", "head") if compare_list else None,
            )
            if "cargo" in bins
            else None
        )
        status = (
            "compile_failed" if not all(compiled[k]["compiled"] for k in ("cargo", "baseline", "head"))
            else ("output_mismatch" if (not rt_result or not rt_result["identical_stdout"]) else "ok")
        )
        row: dict[str, Any] = {"name": name, "status": status, "identical_stdout": bool(rt_result and rt_result["identical_stdout"])}
        row_idx = len(rows)
        for label in all_labels:
            entry = dict(compiled[label])
            if rt_result and label in rt_result["runs"]:
                _attach_runtime_metrics(entry, rt_result["runs"][label], prefix="runtime_", include_match=True)
            else:
                entry.update({"runtime_median_s": None, "runtime_error": None, "output_matches_cargo": False})
            row[label] = entry
            if cg_enabled and label in ("cargo", "baseline", "head") and label in bins:
                cg_tasks.append(((row_idx, label), bins[label], [], None, env))
        if pair_stats := _compute_pair_stats(
            row.get("baseline"), row.get("head"), prefix="runtime_",
            max_regression_pct=max_regression_pct, abs_noise_floor_s=abs_noise_floor_s,
        ):
            row["runtime_stats"] = pair_stats
        rows.append(row)

    if cg_tasks and cg_enabled:
        for (row_idx, label), cg_res in measure_cachegrind_ir_batch(cg_tasks, cachegrind).items():
            rows[row_idx][label]["cachegrind_ir"] = cg_res.get("ir")
            if cg_res.get("error"):
                rows[row_idx][label]["cachegrind_error"] = cg_res["error"]

    out_suite: dict[str, Any] = {"status": "ok", "toolchain": toolchain, "programs": rows}
    if compare_list:
        out_suite["compare"] = compare_list
    return out_suite


# ---------------------------------------------------------------------------
# Suite 1.5: kernels (bench/kernels: 20 O3 crypto/hash/SIMD/inflate/auto-vec)
# ---------------------------------------------------------------------------


def parse_kernels_output(stdout_text: str, stderr_text: str) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Parse bench/kernels stdout (name\\tchecksum) and stderr (name\\titers\\tmin_ns\\tmed_ns)."""
    checksums: dict[str, str] = {}
    for raw in (stdout_text or "").splitlines():
        if not (line := raw.strip()):
            continue
        parts = line.split("\t")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"malformed kernels stdout line: {line!r}")
        checksums[parts[0].strip()] = parts[1].strip()

    timings: dict[str, dict[str, int]] = {}
    for raw in (stderr_text or "").splitlines():
        if not (line := raw.strip()):
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise ValueError(f"malformed kernels stderr line: {line!r}")
        name, iters, min_ns, med_ns = parts[0].strip(), int(parts[1]), int(parts[2]), int(parts[3])
        if not name or iters <= 0 or min_ns < 0 or med_ns < 0:
            raise ValueError(f"invalid kernels timing values: {line!r}")
        timings[name] = {"iters": iters, "min_ns": min_ns, "med_ns": med_ns}
    return checksums, timings


def _geomean_ratios(ratios: list[float]) -> float | None:
    pos = [r for r in ratios if r is not None and r > 0.0 and math.isfinite(r)]
    return round(math.exp(sum(math.log(r) for r in pos) / len(pos)), 4) if pos else None


def run_kernels_suite(
    repo_root: Path,
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    runtime_runs: int = DEFAULT_RUNTIME_RUNS,
    timeout: int = 300,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> dict[str, Any]:
    """Run paired interleaved 3-way O3 benchmark across the 20 internal kernels."""
    src_dir = repo_root / "bench" / "kernels"
    if not (src_dir / "Cargo.toml").is_file():
        return {"status": "skipped", "reason": f"missing {src_dir / 'Cargo.toml'}", "kernels": []}
    base_env = clean_base_env()
    variants, cargo_bin, skip_reason = _resolve_forge_variants(toolchain, baseline, head, base_env)
    if skip_reason:
        return {"status": "skipped", "reason": skip_reason, "kernels": []}

    suite_work = work_dir / "suite-kernels"
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)
    runs = max(1, int(runtime_runs))

    try:
        shared_lock, _, _ = _prefetch_cargo_project(src_dir, suite_work, cargo_bin, toolchain, base_env, locked=True)
        build_tail = ["build", "--release", *(["--locked"] if shared_lock is not None else [])]
        build_results: dict[str, dict[str, Any]] = {}
        built_bins: dict[str, Path] = {}

        for label, prefix_cmd, plugin in variants:
            proj_copy = suite_work / f"proj-{label}"
            _copy_with_lock(src_dir, proj_copy, shared_lock)
            tdir = suite_work / f"target-{label}"
            v_env = _prepare_variant_env(
                base_env, tdir, bdir=suite_work / f"build-{label}",
                fhome=suite_work / f"forge-home-{label}", fstore=suite_work / f"forge-store-{label}", plugin=plugin,
            )
            cold = run_timed(prefix_cmd + build_tail, cwd=proj_copy, env=v_env, timeout=timeout)
            bin_path = find_release_binary(tdir, preferred_name="kernels")
            bin_exists = bool(bin_path and bin_path.is_file())
            cold_ok, cold_fb, cold_err = _inspect_build_run(
                cold, is_forge=plugin is not None, artifact_ok=bin_exists, missing_msg="expected release binary `kernels` not produced"
            )
            build_results[label] = {
                "status": "ok" if cold_ok else "failed",
                "compile_wall_s": round(cold["wall_s"], 4),
                "compile_cpu_s": round(cold["cpu_s"], 4),
                "binary_size_bytes": bin_path.stat().st_size if (cold_ok and bin_path) else None,
                "stripped_size_bytes": stripped_size_bytes(bin_path, strip_scratch) if (cold_ok and bin_path) else None,
                "fallbacks": int(cold_fb["count"]),
                "whole_build_fallback": bool(cold_fb.get("whole_build_fallback")),
                "fallback_details": cold_fb,
                "error": cold_err,
            }
            if cold_ok and bin_path is not None:
                built_bins[label] = bin_path

        labels = [k for k in ("cargo", "baseline", "head") if k in built_bins]
        run_errors: dict[str, str | None] = {k: None for k in ("cargo", "baseline", "head")}
        first_stdout: dict[str, str | None] = {k: None for k in ("cargo", "baseline", "head")}
        checksums_by_label: dict[str, dict[str, str]] = {k: {} for k in ("cargo", "baseline", "head")}
        samples_by_label: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in ("cargo", "baseline", "head")}

        for r in range(runs):
            order = (labels[r % len(labels) :] + labels[: r % len(labels)]) if labels else []
            for label in order:
                if run_errors[label] is not None:
                    continue
                res = run_timed([str(built_bins[label])], env=base_env, timeout=timeout)
                if res["returncode"] != 0:
                    run_errors[label] = f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"
                    continue
                try:
                    ck_map, t_map = parse_kernels_output(res["stdout"], res["stderr"])
                except ValueError as exc:
                    run_errors[label] = str(exc)
                    continue
                missing = [k for k in KERNELS_EXPECTED_NAMES if k not in ck_map or k not in t_map]
                if missing:
                    run_errors[label] = f"missing expected kernel(s): {', '.join(missing[:5])}"
                    continue
                if first_stdout[label] is None:
                    first_stdout[label], checksums_by_label[label] = res["stdout"], ck_map
                elif first_stdout[label] != res["stdout"]:
                    run_errors[label] = "non-deterministic checksum output across rounds"
                    continue
                for kname, td in t_map.items():
                    kd = samples_by_label[label].setdefault(kname, {"iters": td["iters"], "samples_s": [], "min_samples_s": []})
                    kd["samples_s"].append(td["med_ns"] / 1e9)
                    kd["min_samples_s"].append(td["min_ns"] / 1e9)

        ordered_names = list(dict.fromkeys([*KERNELS_EXPECTED_NAMES, *(k for lbl in ("cargo", "baseline", "head") for k in samples_by_label[lbl])]))
        kernel_rows: list[dict[str, Any]] = []
        ratios_h_c, ratios_b_c, ratios_h_b = [], [], []

        for kname in ordered_names:
            iters = next((int(samples_by_label[lbl][kname]["iters"]) for lbl in ("cargo", "baseline", "head") if kname in samples_by_label[lbl]), None)
            ref_ck = checksums_by_label["cargo"].get(kname) if run_errors["cargo"] is None else None
            per_var: dict[str, dict[str, Any]] = {}
            for label in ("cargo", "baseline", "head"):
                kd = samples_by_label[label].get(kname)
                ss, ms = (kd["samples_s"], kd["min_samples_s"]) if kd else ([], [])
                s_sum = summarize_samples(ss)
                ck = checksums_by_label[label].get(kname)
                v_err = run_errors[label] or (build_results[label].get("error") or "build failed" if build_results[label]["status"] != "ok" else None)
                per_var[label] = {
                    "median_s": round(statistics.median(ss), 6) if ss else None,
                    "min_s": round(min(ms), 6) if ms else None,
                    "iqr_s": s_sum["iqr_s"] if s_sum else None,
                    "mad_s": s_sum["mad_s"] if s_sum else None,
                    "samples_s": [round(x, 6) for x in ss],
                    "checksum": ck,
                    "checksum_matches_cargo": bool(v_err is None and ref_ck is not None and ck == ref_ck),
                    "error": v_err,
                }
            ck_identical = all(per_var[k]["error"] is None and per_var[k]["checksum_matches_cargo"] for k in ("cargo", "baseline", "head"))
            c_med, b_med, h_med = per_var["cargo"]["median_s"], per_var["baseline"]["median_s"], per_var["head"]["median_s"]
            h_over_c = round(h_med / c_med, 4) if (c_med and h_med and c_med > 0) else None
            b_over_c = round(b_med / c_med, 4) if (c_med and b_med and c_med > 0) else None
            h_over_b = round(h_med / b_med, 4) if (b_med and h_med and b_med > 0) else None
            for val, lst in ((h_over_c, ratios_h_c), (b_over_c, ratios_b_c), (h_over_b, ratios_h_b)):
                if val is not None:
                    lst.append(val)
            row_status = "failed" if any(per_var[k]["error"] is not None for k in ("cargo", "baseline", "head")) else ("ok" if ck_identical else "checksum_mismatch")
            row: dict[str, Any] = {
                "name": kname, "iters": iters, "status": row_status, "checksum": ref_ck, "checksum_identical": ck_identical,
                "head_over_cargo": h_over_c, "baseline_over_cargo": b_over_c, "head_over_baseline": h_over_b,
                **per_var,
            }
            if per_var["baseline"]["samples_s"] and per_var["head"]["samples_s"]:
                if cmp := compare_timing_samples(
                    per_var["baseline"]["samples_s"], per_var["head"]["samples_s"],
                    max_regression_pct=max_regression_pct, abs_noise_floor_s=abs_noise_floor_s,
                ):
                    row["runtime_stats"] = {"wall": cmp}
            kernel_rows.append(row)

        ck_identical_count = sum(1 for r in kernel_rows if r["checksum_identical"])
        all_ck_identical = len(kernel_rows) == len(KERNELS_EXPECTED_NAMES) and ck_identical_count == len(kernel_rows)
        any_bad = (
            any(build_results[k]["status"] != "ok" or run_errors[k] is not None for k in ("cargo", "baseline", "head"))
            or any(int(build_results[k].get("fallbacks", 0)) > 0 or bool(build_results[k].get("whole_build_fallback")) for k in ("baseline", "head"))
        )
        return {
            "status": "failed" if any_bad else ("ok" if all_ck_identical else "checksum_mismatch"),
            "toolchain": toolchain,
            "runs": runs,
            "kernel_count": len(kernel_rows),
            "checksum_identical_count": ck_identical_count,
            "all_checksums_identical": all_ck_identical,
            "geomean_head_over_cargo": _geomean_ratios(ratios_h_c),
            "geomean_baseline_over_cargo": _geomean_ratios(ratios_b_c),
            "geomean_head_over_baseline": _geomean_ratios(ratios_h_b),
            "lt_1x_llvm_head": sum(1 for r in kernel_rows if r["head_over_cargo"] is not None and r["head_over_cargo"] < 1.0),
            "lt_1x_llvm_baseline": sum(1 for r in kernel_rows if r["baseline_over_cargo"] is not None and r["baseline_over_cargo"] < 1.0),
            "build": build_results,
            "kernels": kernel_rows,
        }
    finally:
        cleanup_directory(suite_work)


# ---------------------------------------------------------------------------
# Suite 2 & 3: Cargo projects (synbench, realworld, laravel, freya, ripgrep, typst)
# ---------------------------------------------------------------------------


def copy_project_tree(
    src: Path, dst: Path, *, ignore_names: tuple[str, ...] = (".git",), ignore_root_only: tuple[str, ...] = ("target",)
) -> None:
    """Copy a project tree preserving symlinks (including dangling fixtures)."""
    src_resolved = src.resolve()
    any_depth, root_only = set(ignore_names), set(ignore_root_only)

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored = {n for n in names if n in any_depth}
        if root_only and Path(dirpath).resolve() == src_resolved:
            ignored.update(n for n in names if n in root_only)
        return ignored

    shutil.copytree(src, dst, symlinks=True, ignore=_ignore)


def find_leaf_rs_file(project_dir: Path, preferred: Path | None = None) -> Path | None:
    for cand in (preferred, project_dir / "src" / "main.rs", project_dir / "src" / "lib.rs"):
        if cand and cand.is_file() and not cand.is_symlink():
            return cand
    rs_files = sorted(
        p for p in project_dir.rglob("*.rs")
        if "target" not in p.parts and ".git" not in p.parts and p.is_file() and not p.is_symlink()
    )
    return rs_files[0] if rs_files else None


def find_release_binary(target_dir: Path, preferred_name: str | None = None, example_name: str | None = None) -> Path | None:
    search_dir = target_dir / "release" / "examples" if example_name else target_dir / "release"
    if not search_dir.is_dir():
        return None
    for target_name in (example_name, preferred_name):
        if target_name:
            for cand in (search_dir / target_name, search_dir / f"{target_name}.exe"):
                if cand.is_file() and os.access(cand, os.X_OK):
                    return cand
    candidates = [
        p for p in search_dir.iterdir()
        if p.is_file() and os.access(p, os.X_OK) and p.suffix not in (".d", ".rlib", ".rmeta", ".so", ".dylib", ".a")
    ]
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


def _run_cargo_rebuilds(
    cmd: list[str],
    proj_copy: Path,
    v_env: dict[str, str],
    entry: dict[str, Any],
    *,
    is_forge: bool,
    leaf_rel_path: str | None,
    timeout: int,
    noop_label: str = "no-op rebuild",
    combined_err: bool = False,
) -> None:
    """Run warm (touch leaf .rs) and no-op rebuilds, updating entry timings/status/errors."""
    leaf = find_leaf_rs_file(proj_copy, (proj_copy / leaf_rel_path) if leaf_rel_path else None)
    steps: list[tuple[str, str, bool]] = [("warm", "warm rebuild", True), ("noop", noop_label, False)]
    for key, step_label, do_touch in steps:
        if do_touch:
            if leaf is None:
                continue
            leaf.write_text(leaf.read_text(encoding="utf-8", errors="replace") + "\n// forge-bench warm touch\n", encoding="utf-8")
        res = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
        ok, fb, err = _inspect_build_run(res, is_forge=is_forge, step_label=step_label, combined_err=combined_err)
        if ok:
            entry[f"{key}_wall_s"] = round(res["wall_s"], 4)
            entry[f"{key}_cpu_s"] = round(res["cpu_s"], 4)
        else:
            entry["status"] = "failed"
            if fb.get("whole_build_fallback"):
                entry["whole_build_fallback"] = True
            entry["error"] = entry["error"] or err


def run_cargo_project_suite(
    suite_name: str,
    src_dir: Path,
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    build_extra_args: list[str] | None = None,
    binary_name: str | None = None,
    example_name: str | None = None,
    leaf_rel_path: str | None = None,
    run_binary: bool = True,
    run_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    runtime_runs: int = DEFAULT_RUNTIME_RUNS,
    timeout: int = 900,
    compare: list[str] | tuple[str, ...] = (),
    blaze_bin: Path | None = None,
    blaze_seed_home: Path | None = None,
    blaze_error: str | None = None,
    cachegrind: dict[str, Any] | None = None,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> dict[str, Any]:
    """Run cold, warm incremental, no-op builds, binary size, runtime & fallback comparison."""
    base_env = clean_base_env(extra_env)
    variants, cargo_bin, skip_reason = _resolve_forge_variants(toolchain, baseline, head, base_env)
    if skip_reason:
        return {"status": "skipped", "reason": skip_reason}

    compare_list = [c for c in compare if c in ALL_COMPARE_COMPILERS]
    suite_work = work_dir / f"suite-{suite_name}"
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)
    shared_lock, _, _ = _prefetch_cargo_project(src_dir, suite_work, cargo_bin, toolchain, base_env)

    results: dict[str, Any] = {}
    built_bins: dict[str, Path] = {}
    per_label_env: dict[str, dict[str, str]] = {}
    build_cmd_tail = ["build", "--release", *(build_extra_args or [])]

    def _new_entry(cold: dict[str, Any], ok: bool, fb: dict[str, Any], err: str | None) -> dict[str, Any]:
        return {
            "status": "ok" if ok else "failed",
            "cold_wall_s": round(cold["wall_s"], 4),
            "cold_cpu_s": round(cold["cpu_s"], 4),
            "warm_wall_s": None, "warm_cpu_s": None, "noop_wall_s": None, "noop_cpu_s": None,
            "binary_size_bytes": None, "stripped_size_bytes": None,
            "fallbacks": fb["count"],
            "whole_build_fallback": bool(fb.get("whole_build_fallback")),
            "fallback_details": fb,
            "error": err,
        }

    for label, prefix_cmd, plugin in variants:
        proj_copy = suite_work / f"proj-{label}"
        _copy_with_lock(src_dir, proj_copy, shared_lock)
        tdir = suite_work / f"target-{label}"
        v_env = _prepare_variant_env(
            base_env, tdir, bdir=suite_work / f"build-{label}",
            fhome=suite_work / f"forge-home-{label}", fstore=suite_work / f"forge-store-{label}", plugin=plugin,
        )
        cmd = prefix_cmd + build_cmd_tail
        cold = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
        cold_ok, cold_fb, cold_err = _inspect_build_run(cold, is_forge=plugin is not None)
        entry = _new_entry(cold, cold_ok, cold_fb, cold_err)
        if cold_ok:
            _run_cargo_rebuilds(cmd, proj_copy, v_env, entry, is_forge=plugin is not None, leaf_rel_path=leaf_rel_path, timeout=timeout)
            bin_path = find_release_binary(tdir, preferred_name=binary_name, example_name=example_name)
            if bin_path and bin_path.is_file():
                entry["binary_size_bytes"] = bin_path.stat().st_size
                entry["stripped_size_bytes"] = stripped_size_bytes(bin_path, strip_scratch)
                built_bins[label] = bin_path
        results[label] = entry

    if "cranelift" in compare_list:
        clif_ok, clif_err = is_cranelift_available(toolchain, base_env)
        if not clif_ok:
            results["cranelift"] = _skipped_cargo_entry(clif_err or "cranelift unavailable")
        else:
            proj_copy = suite_work / "proj-cranelift"
            _copy_with_lock(src_dir, proj_copy, shared_lock)
            tdir = suite_work / "target-cranelift"
            c_env = _prepare_variant_env(
                base_env, tdir, bdir=suite_work / "build-cranelift",
                extra={"CARGO_PROFILE_RELEASE_CODEGEN_BACKEND": "cranelift", **({} if toolchain.startswith("nightly") else {"RUSTC_BOOTSTRAP": "1"})},
            )
            cmd = [cargo_bin, f"+{toolchain}", "build", "--release", "-Zcodegen-backend", *(build_extra_args or [])]
            cold = run_timed(cmd, cwd=proj_copy, env=c_env, timeout=timeout)
            cold_ok, cold_fb, cold_err = _inspect_build_run(cold, is_forge=False)
            c_entry = _new_entry(cold, cold_ok, cold_fb, cold_err)
            if cold_ok:
                _run_cargo_rebuilds(cmd, proj_copy, c_env, c_entry, is_forge=False, leaf_rel_path=leaf_rel_path, timeout=timeout, noop_label="noop rebuild")
                bin_path = find_release_binary(tdir, preferred_name=binary_name, example_name=example_name)
                if bin_path and bin_path.is_file():
                    c_entry["binary_size_bytes"] = bin_path.stat().st_size
                    c_entry["stripped_size_bytes"] = stripped_size_bytes(bin_path, strip_scratch)
                    built_bins["cranelift"] = bin_path
            results["cranelift"] = c_entry

    if "blaze" in compare_list:
        if blaze_bin is None or blaze_seed_home is None:
            results["blaze"] = _skipped_cargo_entry(blaze_error or "blaze binary unavailable")
        elif example_name:
            results["blaze"] = _skipped_cargo_entry(f"blaze build does not support --example {example_name}")
        else:
            proj_copy = suite_work / "proj-blaze"
            _copy_with_lock(src_dir, proj_copy, shared_lock)
            b_env = blaze_subprocess_env(base_env, clone_blaze_isolated_home(blaze_seed_home, suite_work / "blaze-home"))
            out_rel = f"{binary_name or suite_name}.blaze"
            out_bin = proj_copy / out_rel
            cmd = [str(blaze_bin), "build", "--allow-unsafe", "-o", out_rel]
            cold = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)
            if cold["returncode"] != 0:
                extra_unsafe = extract_blaze_unsafe_script_flags((cold["stderr"] or "") + "\n" + (cold["stdout"] or ""))
                if extra_unsafe:
                    cleanup_directory(proj_copy / ".blaze")
                    out_bin.unlink(missing_ok=True)
                    b_env = blaze_subprocess_env(base_env, clone_blaze_isolated_home(blaze_seed_home, suite_work / "blaze-home"))
                    cmd = [*cmd, *extra_unsafe]
                    cold = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)
            cold_ok, cold_fb, cold_err = _inspect_build_run(cold, is_forge=False, artifact_ok=out_bin.is_file(), combined_err=True)
            b_entry = _new_entry(cold, cold_ok, cold_fb, cold_err)
            if cold_ok:
                _run_cargo_rebuilds(
                    cmd, proj_copy, b_env, b_entry, is_forge=False, leaf_rel_path=leaf_rel_path,
                    timeout=timeout, noop_label="noop rebuild", combined_err=True,
                )
                if out_bin.is_file():
                    b_entry["binary_size_bytes"] = out_bin.stat().st_size
                    b_entry["stripped_size_bytes"] = stripped_size_bytes(out_bin, strip_scratch)
                    built_bins["blaze"] = out_bin
                    per_label_env["blaze"] = b_env
            results["blaze"] = b_entry

    runtime_info = pair_stats = None
    if run_binary and "cargo" in built_bins:
        runtime_info = interleaved_runtime(
            built_bins, run_args or [], runs=runtime_runs, warmup=1 if runtime_runs >= 3 else 0,
            env=base_env, per_label_env=per_label_env or None,
            core_labels=("cargo", "baseline", "head") if compare_list else None,
        )
        for label in ("cargo", "baseline", "head", *compare_list):
            if label in results and label in runtime_info["runs"]:
                _attach_runtime_metrics(results[label], runtime_info["runs"][label], prefix="runtime_", include_match=True)
        pair_stats = _compute_pair_stats(
            results.get("baseline"), results.get("head"), prefix="runtime_",
            max_regression_pct=max_regression_pct, abs_noise_floor_s=abs_noise_floor_s,
        )
        if cachegrind and cachegrind.get("available"):
            cg_tasks = [(lbl, built_bins[lbl], list(run_args or []), None, base_env) for lbl in ("cargo", "baseline", "head") if lbl in built_bins]
            for label, cg_res in measure_cachegrind_ir_batch(cg_tasks, cachegrind).items():
                results[label]["cachegrind_ir"] = cg_res.get("ir")
                if cg_res.get("error"):
                    results[label]["cachegrind_error"] = cg_res["error"]

    overall_status = (
        "failed" if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head"))
        else ("output_mismatch" if (runtime_info and not runtime_info["identical_stdout"]) else "ok")
    )
    out: dict[str, Any] = {
        "status": overall_status,
        "toolchain": toolchain,
        "identical_stdout": runtime_info["identical_stdout"] if runtime_info else None,
        "cargo": results["cargo"], "baseline": results["baseline"], "head": results["head"],
    }
    if pair_stats:
        out["runtime_stats"] = pair_stats
    if compare_list:
        out["compare"] = compare_list
        for cmp_label in compare_list:
            out[cmp_label] = results[cmp_label]
    return out


def prepare_synbench_input(repo_root: Path, work_dir: Path) -> Path:
    """Create a deterministic Rust source file for synbench runtime measurement."""
    out_file = work_dir / "synbench-input.rs"
    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        parts: list[str] = []
        total_len = 0
        for rs in sorted(crates_dir.rglob("*.rs")):
            chunk = "".join(
                ln for ln in rs.read_text(encoding="utf-8", errors="replace").splitlines(True)
                if not ln.lstrip().startswith(("//!", "#!["))
            )
            parts.append(chunk)
            total_len += len(chunk)
            if total_len >= 512 * 1024:
                break
        if parts:
            out_file.write_text("\n".join(parts), encoding="utf-8")
            return out_file
    staged = repo_root / "bench" / "compile" / "synbench" / "synbench-input.rs"
    shutil.copy2(staged if staged.is_file() else (repo_root / "bench" / "compile" / "synbench" / "src" / "main.rs"), out_file)
    return out_file


def prepare_ripgrep_fixture(work_dir: Path) -> Path:
    """Create a deterministic multi-file text corpus for ripgrep CLI benchmarking."""
    fixture_dir = work_dir / "ripgrep-fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    words = ("alpha", "beta", "gamma", "delta", "kernel", "vector", "codegen", "module", "scalar", "stream", "buffer", "search")
    state = 0x1234_5678_9ABC_DEF1
    for shard_idx in range(16):
        lines: list[str] = []
        for line_idx in range(2500):
            state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            w0, w1, w2 = words[(state >> 16) % len(words)], words[(state >> 24) % len(words)], words[(state >> 32) % len(words)]
            num = (state >> 40) % 10000
            if (line_idx + shard_idx) % 23 == 0:
                lines.append(f"line={line_idx:04d} shard={shard_idx:02d} tag=forge_{w0}_{num:04d} payload={w1}_{w2}")
            else:
                lines.append(f"line={line_idx:04d} shard={shard_idx:02d} item={w0}_{w1}_{w2} count={num:04d}")
        (fixture_dir / f"shard_{shard_idx:02d}.txt").write_text(("\n".join(lines) + "\n") * 24, encoding="utf-8")
    return fixture_dir


def prepare_typst_fixture(work_dir: Path) -> Path:
    """Create a deterministic single-page Typst document for SVG compile benchmarking."""
    fixture_dir = work_dir / "typst-fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    doc = fixture_dir / "bench-doc.typ"
    doc.write_text(
        "#set page(height: auto, width: 210mm, margin: 15mm)\n#set text(size: 10pt)\n\n"
        "= Forge Typst Benchmark Document\n\n"
        "This deterministic document exercises Typst parsing, scripting, math layout, tables, and SVG rendering\n"
        "using only embedded fonts.\n\n"
        "== Series & Equations\n\n"
        "$ sum_(k=1)^n 1 / k^2 = pi^2 / 6, quad integral_0^1 x^m (1 - x)^n d x = (m! n!) / (m + n + 1)! $\n\n"
        "== Generated Summary Table\n\n"
        "#let rows = range(1, 61).map(i => ([#i], [kernel-#i], [#calc.rem(i * 37 + 11, 997)], [#calc.round(i * 1.6180339, digits: 3)]))\n\n"
        "#table(columns: (auto, 1fr, auto, auto), [*Idx*], [*Kernel*], [*Hash*], [*Ratio*], ..rows.flatten())\n\n"
        "== Structured Sections\n\n"
        "#for s in range(1, 13) [\n  === Section #s\n"
        "  Deterministic paragraph #s verifying layout stability across `cargo` (LLVM) and Forge codegen.\n"
        "  - Item #s.1: value = #(s * s + 3 * s + 7)\n  - Item #s.2: checksum = #(calc.rem(s * 7919, 65521))\n]\n",
        encoding="utf-8",
    )
    return doc


def clone_or_use_repo(
    repo_url: str, local_dir: str | None, dest_dir: Path, *, ref: str | None = None, recurse_submodules: bool = False
) -> tuple[Path | None, str | None]:
    if local_dir:
        p = Path(local_dir).resolve()
        return (p, None) if p.is_dir() else (None, f"provided directory does not exist: {p}")
    if ref:
        safe_ref = validate_git_ref(ref)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for cmd in (["git", "init", "-q"], ["git", "remote", "add", "origin", repo_url], ["git", "fetch", "--depth", "1", "origin", "--", safe_ref], ["git", "checkout", "-q", "FETCH_HEAD"]):
            res = run_timed(cmd, cwd=dest_dir, timeout=300)
            if res["returncode"] != 0:
                return None, f"{' '.join(cmd)} failed: {extract_error_snippet(res['stderr'] or res['stdout'])}"
        if FULL_GIT_SHA_RE.fullmatch(safe_ref):
            rev = run_timed(["git", "rev-parse", "HEAD"], cwd=dest_dir, timeout=30)
            if rev["returncode"] != 0:
                return None, f"git rev-parse HEAD failed: {extract_error_snippet(rev['stderr'] or rev['stdout'])}"
            actual_sha = (rev.get("stdout") or "").strip().lower()
            if actual_sha != safe_ref.lower():
                return None, f"checked out commit {actual_sha or '<empty>'} does not match pinned ref {safe_ref}"
        if recurse_submodules:
            sub_cmd = ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"]
            res = run_timed(sub_cmd, cwd=dest_dir, timeout=300)
            if res["returncode"] != 0:
                return None, f"{' '.join(sub_cmd)} failed: {extract_error_snippet(res['stderr'] or res['stdout'])}"
        return dest_dir, None
    clone_cmd = ["git", "clone", "--depth", "1", *(["--recurse-submodules", "--shallow-submodules"] if recurse_submodules else []), repo_url, str(dest_dir)]
    res = run_timed(clone_cmd, timeout=300)
    if res["returncode"] != 0:
        return None, f"git clone {repo_url} failed: {extract_error_snippet(res['stderr'] or res['stdout'])}"
    return dest_dir, None


def prepare_skia_env(work_dir: Path, skia_tarball: str | None) -> dict[str, str]:
    env: dict[str, str] = {"CI": "true"}
    if skia_tarball and (p := Path(skia_tarball).resolve()).is_file():
        env["SKIA_BINARIES_URL"] = p.as_uri()
        return env
    existing = os.environ.get("SKIA_BINARIES_URL", "").strip()
    if existing.startswith("file://"):
        env["SKIA_BINARIES_URL"] = existing
    elif existing.startswith(("http://", "https://")):
        cached = work_dir / "skia-binaries.tar.gz"
        try:
            req = urllib.request.Request(existing, headers={"User-Agent": CRATES_IO_USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, open(cached, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            env["SKIA_BINARIES_URL"] = cached.resolve().as_uri()
        except Exception:
            env["SKIA_BINARIES_URL"] = existing
    return env


# ---------------------------------------------------------------------------
# Suite 3.5: shopify (benchmarks/shopify-function, wasm32-wasip1)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _scoped_path(env: dict[str, str] | None) -> Iterator[None]:
    """Temporarily apply env['PATH'] while calling helpers in benchmarks/shopify-function/run.py."""
    new_path = (env or {}).get("PATH")
    old_path = os.environ.get("PATH")
    if not new_path or new_path == old_path:
        yield
        return
    os.environ["PATH"] = new_path
    try:
        yield
    finally:
        if old_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old_path


def measure_wasm_code_stats(wasm_path: Path, env: dict[str, str] | None = None) -> dict[str, int | None] | None:
    """Return {code_bytes, static_instrs, locals} via benchmarks/shopify-function/run.py."""
    if not wasm_path.is_file():
        return None
    with _scoped_path(env):
        stats = _SHOPIFY.code_stats(wasm_path)
    if stats is None:
        return None
    code_bytes, static_instrs, locals_ = stats
    return {"code_bytes": code_bytes, "static_instrs": static_instrs, "locals": locals_}


class ShopifyWasmRunner:
    """Adapter over benchmarks/shopify-function/run.py Runner returning (stdout_bytes, instrs)."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self.env = env
        with _scoped_path(env):
            try:
                self._runner: Any = _SHOPIFY.Runner()
                self.name: str | None = self._runner.name
            except SystemExit:
                self._runner = None
                self.name = None

    @property
    def available(self) -> bool:
        return self._runner is not None

    def run(self, wasm_path: Path, payload: str, *, timeout: int = 120) -> tuple[bytes, int | None]:
        if self._runner is None:
            raise RuntimeError("no wasm runner available (install function-runner, `pip install wasmtime`, or wasmtime CLI)")
        with _scoped_path(self.env):
            try:
                out_str, instrs = self._runner(wasm_path, payload)
            except subprocess.CalledProcessError as exc:
                err = extract_error_snippet((exc.stderr or "") + "\n" + (exc.stdout or ""))
                raise RuntimeError(f"{self.name} exit {exc.returncode}: {err}") from exc
            except Exception as exc:
                raise RuntimeError(f"{self.name} failed: {exc}") from exc
        return out_str.encode("utf-8"), (int(instrs) if instrs is not None else None)


def run_shopify_suite(
    repo_root: Path,
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    profiles: list[str] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run 3-way Shopify Function (wasm32-wasip1) benchmark across selected profiles."""
    src_dir = repo_root / "benchmarks" / "shopify-function"
    if not (src_dir / "Cargo.toml").is_file():
        return {"status": "skipped", "reason": f"missing {src_dir / 'Cargo.toml'}", "profiles": []}
    selected_profiles = validate_shopify_profiles(",".join(profiles)) if profiles is not None else list(DEFAULT_SHOPIFY_PROFILES)

    base_env = clean_base_env()
    for var in ("FORGE_BUILD_STD", "CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_PROFILE_RELEASE_LTO"):
        base_env.pop(var, None)
    variants, cargo_bin, skip_reason = _resolve_forge_variants(toolchain, baseline, head, base_env)
    if skip_reason:
        return {"status": "skipped", "reason": skip_reason, "profiles": []}
    target_ok, target_err = ensure_rust_target_installed(toolchain, SHOPIFY_TARGET, base_env)
    if not target_ok:
        return {"status": "skipped", "reason": target_err or f"missing {SHOPIFY_TARGET} target for toolchain {toolchain}", "profiles": []}
    runner = ShopifyWasmRunner(base_env)
    if not runner.available:
        return {"status": "skipped", "reason": "no wasm runner available (install function-runner, `pip install wasmtime`, or wasmtime CLI)", "profiles": []}

    suite_work = work_dir / "suite-shopify"
    suite_work.mkdir(parents=True, exist_ok=True)
    shared_lock, fetch_copy, _ = _prefetch_cargo_project(src_dir, suite_work, cargo_bin, toolchain, base_env)
    carts = {n: make_shopify_cart(n) for n in SHOPIFY_CART_SIZES}
    has_wasm_tools = bool(shutil.which("wasm-tools", path=base_env.get("PATH")))

    profile_rows: list[dict[str, Any]] = []
    for prof in selected_profiles:
        is_std = prof in SHOPIFY_STD_PROFILES
        prof_overrides = SHOPIFY_PROFILES[SHOPIFY_STD_PROFILES[prof] if is_std else prof]
        safe_prof = re.sub(r"[^A-Za-z0-9._-]", "_", prof)
        v_results: dict[str, dict[str, Any]] = {}
        variant_outputs: dict[str, dict[int, bytes]] = {}

        for label, prefix_cmd, plugin in variants:
            proj_copy = suite_work / f"proj-{safe_prof}-{label}"
            tdir = suite_work / f"target-{safe_prof}-{label}"
            bdir = suite_work / f"build-{safe_prof}-{label}"
            fhome = suite_work / f"forge-home-{safe_prof}-{label}"
            fstore = suite_work / f"forge-store-{safe_prof}-{label}"
            try:
                _copy_with_lock(src_dir, proj_copy, shared_lock)
                extra_vars = {f"CARGO_PROFILE_RELEASE_{k}": v for k, v in prof_overrides.items()}
                if plugin is not None and is_std:
                    extra_vars["FORGE_BUILD_STD"] = "1"
                v_env = _prepare_variant_env(base_env, tdir, bdir=bdir, fhome=fhome, fstore=fstore, plugin=plugin, extra=extra_vars)
                cmd = prefix_cmd + ["build", "--release", "--target", SHOPIFY_TARGET]
                clean = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
                wasm_path = tdir / SHOPIFY_TARGET / "release" / "shopify-function-bench.wasm"
                clean_ok, clean_fb, clean_err = _inspect_build_run(
                    clean, is_forge=plugin is not None, artifact_ok=wasm_path.is_file(),
                    missing_msg=f"expected wasm artifact not produced: {wasm_path.name}",
                )
                entry: dict[str, Any] = {
                    "status": "ok" if clean_ok else "failed",
                    "clean_wall_s": round(clean["wall_s"], 4), "clean_cpu_s": round(clean["cpu_s"], 4),
                    "incr_wall_s": None, "incr_cpu_s": None,
                    "wasm_size_bytes": None, "size_limit_pct": None, "gzip_size_bytes": None,
                    "code_bytes": None, "static_instrs": None, "locals": None,
                    "exec_3": None, "exec_50": None, "exec_200": None,
                    "output_matches_cargo": False, "runtime_error": None,
                    "fallbacks": clean_fb["count"],
                    "whole_build_fallback": bool(clean_fb.get("whole_build_fallback")),
                    "fallback_details": clean_fb,
                    "error": clean_err,
                }
                if clean_ok:
                    data = wasm_path.read_bytes()
                    entry["wasm_size_bytes"] = len(data)
                    entry["size_limit_pct"] = round(100.0 * len(data) / SHOPIFY_SIZE_LIMIT, 2)
                    entry["gzip_size_bytes"] = len(gzip.compress(data, compresslevel=9))
                    if stats := measure_wasm_code_stats(wasm_path, base_env):
                        entry.update({k: stats.get(k) for k in ("code_bytes", "static_instrs", "locals")})
                    outs: dict[int, bytes] = {}
                    for n in SHOPIFY_CART_SIZES:
                        try:
                            out_bytes, instr_count = runner.run(wasm_path, carts[n], timeout=timeout)
                            entry[f"exec_{n}"] = instr_count
                            outs[n] = out_bytes
                        except Exception as exc:
                            entry["runtime_error"] = f"cart {n}L: {exc}"
                            entry["status"] = "failed"
                            entry["error"] = f"wasm execution failed (cart {n}L: {exc})"
                            break
                    if entry["runtime_error"] is None:
                        variant_outputs[label] = outs
                    leaf = proj_copy / "src" / "main.rs"
                    if entry["status"] == "ok" and leaf.is_file() and not leaf.is_symlink():
                        leaf.write_text(leaf.read_text(encoding="utf-8", errors="replace") + "\n// forge-bench incr touch\n", encoding="utf-8")
                        incr = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
                        incr_ok, incr_fb, incr_err = _inspect_build_run(incr, is_forge=plugin is not None, step_label="incr rebuild")
                        if incr_ok:
                            entry["incr_wall_s"] = round(incr["wall_s"], 4)
                            entry["incr_cpu_s"] = round(incr["cpu_s"], 4)
                        else:
                            entry["status"] = "failed"
                            if incr_fb.get("whole_build_fallback"):
                                entry["whole_build_fallback"] = True
                            entry["error"] = incr_err
                v_results[label] = entry
            finally:
                for p in (proj_copy, tdir, bdir, fhome, fstore):
                    cleanup_directory(p)

        json_mismatches: list[dict[str, Any]] = []
        cargo_outs = variant_outputs.get("cargo", {})
        cargo_has_all = len(cargo_outs) == len(SHOPIFY_CART_SIZES)
        for label in ("cargo", "baseline", "head"):
            v_outs = variant_outputs.get(label, {})
            if cargo_has_all and len(v_outs) == len(SHOPIFY_CART_SIZES):
                matches_all = True
                for n in SHOPIFY_CART_SIZES:
                    if v_outs[n] != cargo_outs[n]:
                        matches_all = False
                        json_mismatches.append({
                            "cart_lines": n, "variant": label,
                            "detail": f"JSON stdout differed from cargo on {n}L cart ({len(v_outs[n])}B vs {len(cargo_outs[n])}B)",
                        })
                v_results[label]["output_matches_cargo"] = matches_all
            else:
                v_results[label]["output_matches_cargo"] = False

        identical_json = not json_mismatches and all(len(variant_outputs.get(k, {})) == len(SHOPIFY_CART_SIZES) for k in ("cargo", "baseline", "head"))
        prof_status = (
            "failed" if any(v_results[k]["status"] != "ok" for k in ("cargo", "baseline", "head"))
            else ("ok" if identical_json else "output_mismatch")
        )
        profile_rows.append({
            "profile": prof, "build_std": is_std, "status": prof_status,
            "identical_json": identical_json, "json_mismatches": json_mismatches,
            "cargo": v_results["cargo"], "baseline": v_results["baseline"], "head": v_results["head"],
        })

    cleanup_directory(fetch_copy)
    overall_status = (
        "failed" if any(r["status"] == "failed" for r in profile_rows)
        else ("output_mismatch" if any(r["status"] == "output_mismatch" for r in profile_rows) else "ok")
    )
    return {
        "status": overall_status, "toolchain": toolchain, "target": SHOPIFY_TARGET,
        "runner": runner.name, "wasm_tools": has_wasm_tools,
        "size_limit_bytes": SHOPIFY_SIZE_LIMIT, "instr_limit": SHOPIFY_INSTR_LIMIT,
        "cart_sizes": list(SHOPIFY_CART_SIZES), "profiles": profile_rows,
    }


# ---------------------------------------------------------------------------
# Suite 4.5: poquelin & Suite 4.6: worktree-stress
# ---------------------------------------------------------------------------


def _finalize_scenario_variant(
    sc_names: tuple[str, ...],
    sc_map: dict[str, dict[str, Any]],
    *,
    is_forge: bool,
    extra_fb: list[dict[str, Any]] | None = None,
    wall_key: str = "wall_median_s",
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Roll up scenario statuses, fallbacks, and 1st/2nd worktree-edit ratio for a variant."""
    all_fb_list: list[dict[str, Any]] = list(extra_fb or ())
    fb_by_scenario: dict[str, dict[str, Any]] = {}
    first_err: str | None = None
    any_failed = False

    for sc_name in sc_names:
        sc_sum = sc_map[sc_name]
        if is_forge:
            fb_det = sc_sum["fallback_details"]
            all_fb_list.append(fb_det)
            if fb_det.get("count", 0) > 0 or fb_det.get("whole_build_fallback"):
                fb_by_scenario[sc_name] = fb_det
        if sc_sum["status"] == "failed":
            any_failed = True
            first_err = first_err or f"{sc_name}: {sc_sum.get('error') or 'failed'}"

    merged_fb = merge_fallback_details(all_fb_list) if is_forge else _empty_fallback()
    if merged_fb.get("whole_build_fallback"):
        any_failed = True
        first_err = first_err or f"whole-build LLVM fallback: {merged_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"

    e1_sc, e2_sc = sc_map.get("edit-first-after-worktree") or {}, sc_map.get("edit-second-after-worktree") or {}
    e1_w, e2_w = e1_sc.get(wall_key), e2_sc.get(wall_key)
    ratio = (
        round(float(e1_w) / float(e2_w), 3)
        if (e1_sc.get("status") == "ok" and e2_sc.get("status") == "ok" and e1_w is not None and e2_w is not None and float(e2_w) > 0.0)
        else None
    )
    return {
        "status": "failed" if any_failed else "ok",
        "scenarios": sc_map,
        "first_vs_second_edit_ratio": ratio,
        **(extra_fields or {}),
        "fallbacks": merged_fb["count"],
        "whole_build_fallback": bool(merged_fb["whole_build_fallback"]),
        "fallback_details": merged_fb,
        "forge_fallback_warnings": {
            "total_unique_crates": merged_fb["count"],
            "whole_build_fallback": bool(merged_fb["whole_build_fallback"]),
            "crates": merged_fb["crates"],
            "by_scenario": fb_by_scenario,
        },
        "error": first_err,
    }


def summarize_timed_runs(runs: list[dict[str, Any]], *, check_fallbacks: bool = False) -> dict[str, Any]:
    """Summarize repeated run_timed results with median(utime_i + stime_i) and failed-run exclusion."""
    if not runs:
        return {
            "status": "skipped", "runs_total": 0, "runs_ok": 0, "runs_failed": 0,
            "wall_median_s": None, "wall_min_s": None, "wall_max_s": None, "wall_samples_s": [],
            "cpu_median_s": None, "cpu_min_s": None, "cpu_max_s": None, "cpu_samples_s": [],
            "fallbacks": 0, "whole_build_fallback": False, "fallback_details": _empty_fallback(), "error": None,
        }

    wall_samples: list[float] = []
    cpu_samples: list[float] = []
    fb_list: list[dict[str, Any]] = []
    runs_ok = runs_failed = 0
    first_error: str | None = None

    for run in runs:
        combined_out = "\n".join(p for p in (run.get("stderr") or "", run.get("stdout") or "") if p)
        fb = parse_forge_fallbacks(combined_out) if check_fallbacks else _empty_fallback()
        if check_fallbacks:
            fb_list.append(fb)
        whole_fb = bool(fb.get("whole_build_fallback"))
        rc, timed_out = run.get("returncode"), bool(run.get("timed_out"))
        if rc == 0 and not timed_out and not whole_fb:
            runs_ok += 1
            if run.get("wall_s") is not None:
                wall_samples.append(max(0.0, float(run["wall_s"])))
            if run.get("utime_s") is not None and run.get("stime_s") is not None:
                cpu_samples.append(max(0.0, float(run["utime_s"])) + max(0.0, float(run["stime_s"])))
            elif run.get("cpu_s") is not None:
                cpu_samples.append(max(0.0, float(run["cpu_s"])))
        else:
            runs_failed += 1
            if first_error is None:
                if whole_fb:
                    first_error = f"whole-build LLVM fallback: {fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                elif timed_out:
                    first_error = extract_error_snippet(combined_out) or "timed out"
                else:
                    first_error = extract_error_snippet(combined_out) or f"exit code {rc}"

    merged_fb = merge_fallback_details(fb_list) if check_fallbacks else _empty_fallback()
    wall_stats, cpu_stats = summarize_samples(wall_samples), summarize_samples(cpu_samples)
    return {
        "status": "ok" if runs_failed == 0 else "failed",
        "runs_total": len(runs), "runs_ok": runs_ok, "runs_failed": runs_failed,
        "wall_median_s": round(wall_stats["median_s"], 4) if wall_stats else None,
        "wall_min_s": round(wall_stats["min_s"], 4) if wall_stats else None,
        "wall_max_s": round(wall_stats["max_s"], 4) if wall_stats else None,
        "wall_samples_s": [round(x, 4) for x in wall_samples],
        "cpu_median_s": round(cpu_stats["median_s"], 4) if cpu_stats else None,
        "cpu_min_s": round(cpu_stats["min_s"], 4) if cpu_stats else None,
        "cpu_max_s": round(cpu_stats["max_s"], 4) if cpu_stats else None,
        "cpu_samples_s": [round(x, 4) for x in cpu_samples],
        "fallbacks": merged_fb["count"],
        "whole_build_fallback": bool(merged_fb["whole_build_fallback"]),
        "fallback_details": merged_fb,
        "error": first_error,
    }


def _apply_poquelin_body_edit(proj_dir: Path, original_text: str, tag: str) -> None:
    if original_text.count(POQUELIN_BODY_EDIT_NEEDLE) != 1:
        raise ValueError(f"expected exactly 1 occurrence of body edit target in {POQUELIN_BODY_EDIT_REL_PATH}")
    repl = f'format!("{{what}} is {{size}} {{unit}}, above the limit of {{limit}} {{unit}} [{tag}]")'
    (proj_dir / POQUELIN_BODY_EDIT_REL_PATH).write_text(original_text.replace(POQUELIN_BODY_EDIT_NEEDLE, repl, 1), encoding="utf-8")


def _apply_poquelin_iface_edit(proj_dir: Path, original_text: str, delta: int) -> None:
    if original_text.count(POQUELIN_IFACE_EDIT_NEEDLE) != 1:
        raise ValueError(f"expected exactly 1 occurrence of interface edit target in {POQUELIN_IFACE_EDIT_REL_PATH}")
    repl = f"pub const MAINTENANCE_LOCK: i64 = 0x706f_7175_656c_696e + {delta};"
    (proj_dir / POQUELIN_IFACE_EDIT_REL_PATH).write_text(original_text.replace(POQUELIN_IFACE_EDIT_NEEDLE, repl, 1), encoding="utf-8")


def _skipped_poquelin_scenario(reason: str) -> dict[str, Any]:
    out = summarize_timed_runs([], check_fallbacks=False)
    out["error"] = reason
    return out


def run_poquelin_suite(
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    poquelin_dir: str | None = None,
    poquelin_ref: str | None = DEFAULT_POQUELIN_REF,
    noop_runs: int = DEFAULT_POQUELIN_NOOP_RUNS,
    edit_runs: int = DEFAULT_POQUELIN_EDIT_RUNS,
    test_edit_runs: int = DEFAULT_POQUELIN_TEST_EDIT_RUNS,
    timeout: int = 1200,
) -> dict[str, Any]:
    """Run the 3-way multi-crate poquelin developer-workflow benchmark suite."""
    base_env = clean_base_env()
    for var in ("CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"):
        base_env.pop(var, None)
    variants, cargo_bin, skip_reason = _resolve_forge_variants(toolchain, baseline, head, base_env)
    if skip_reason:
        return {"status": "skipped", "reason": skip_reason}

    noop_runs, edit_runs, test_edit_runs = max(1, int(noop_runs)), max(1, int(edit_runs)), max(1, int(test_edit_runs))
    src_dir, clone_err = clone_or_use_repo(POQUELIN_REPO_URL, poquelin_dir, work_dir / "poquelin-origin", ref=poquelin_ref or None)
    if not src_dir:
        return {"status": "skipped", "reason": clone_err or "failed to clone poquelin"}

    body_src, iface_src = src_dir / POQUELIN_BODY_EDIT_REL_PATH, src_dir / POQUELIN_IFACE_EDIT_REL_PATH
    if not body_src.is_file() or not iface_src.is_file():
        return {"status": "error", "error": f"poquelin checkout missing expected edit targets: {POQUELIN_BODY_EDIT_REL_PATH}, {POQUELIN_IFACE_EDIT_REL_PATH}"}
    orig_body_text = body_src.read_text(encoding="utf-8", errors="replace")
    orig_iface_text = iface_src.read_text(encoding="utf-8", errors="replace")
    if orig_body_text.count(POQUELIN_BODY_EDIT_NEEDLE) != 1:
        return {"status": "error", "error": f"body edit anchor not found uniquely in {POQUELIN_BODY_EDIT_REL_PATH}"}
    if orig_iface_text.count(POQUELIN_IFACE_EDIT_NEEDLE) != 1:
        return {"status": "error", "error": f"interface edit anchor not found uniquely in {POQUELIN_IFACE_EDIT_REL_PATH}"}

    suite_work = work_dir / "suite-poquelin"
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)
    shared_lock, fetch_copy, fetch_err = _prefetch_cargo_project(
        src_dir, suite_work, cargo_bin, toolchain, base_env, timeout=timeout, require_ok=True
    )
    if fetch_err:
        return {"status": "error", "error": f"poquelin {fetch_err}"}
    cleanup_directory(fetch_copy)

    variant_meta: dict[str, dict[str, Any]] = {}
    scenario_runs: dict[str, dict[str, list[dict[str, Any]]]] = {lbl: {sc: [] for sc in POQUELIN_SCENARIOS} for lbl, _, _ in variants}
    extra_fb_details: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl, _, _ in variants}
    second_checkout_disk: dict[str, dict[str, Any] | None] = {lbl: None for lbl, _, _ in variants}
    release_bins: dict[str, dict[str, dict[str, int | None]]] = {lbl: {} for lbl, _, _ in variants}

    for label, prefix_cmd, plugin in variants:
        proj1 = suite_work / f"proj-{label}-1"
        _copy_with_lock(src_dir, proj1, shared_lock)
        tdir1, tdir2 = suite_work / f"target-{label}-1", suite_work / f"target-{label}-2"
        fhome = (suite_work / f"forge-home-{label}").resolve() if plugin is not None else None
        fstore = (fhome / "store") if fhome is not None else None
        forge_extra = {"FORGE_NATIVE_CACHE": "1"} if plugin is not None else None
        env1 = _prepare_variant_env(base_env, tdir1, fhome=fhome, fstore=fstore, plugin=plugin, extra=forge_extra)
        env2_extra = {"FORGE_NATIVE_CACHE": "1", "FORGE_VERBOSE": "1"} if plugin is not None else None
        env2 = _prepare_variant_env(base_env, tdir2, fhome=fhome, fstore=fstore, plugin=plugin, extra=env2_extra)
        variant_meta[label] = {
            "prefix_cmd": prefix_cmd, "is_forge": plugin is not None,
            "proj1": proj1, "tdir1": tdir1, "proj2": suite_work / f"proj-{label}-2", "tdir2": tdir2,
            "fhome": fhome, "env1": env1, "env2": env2,
        }

    def _order(labels: list[str], r_idx: int) -> list[str]:
        return (labels[r_idx % len(labels) :] + labels[: r_idx % len(labels)]) if labels else []

    def _run_v(label: str, cargo_args: list[str], *, use_two: bool = False) -> dict[str, Any]:
        m = variant_meta[label]
        return run_timed(m["prefix_cmd"] + cargo_args, cwd=m["proj2"] if use_two else m["proj1"], env=m["env2"] if use_two else m["env1"], timeout=timeout)

    def _sync_reset(label: str, rel_path: str, orig_text: str, *, rebuild: bool = True) -> None:
        m = variant_meta[label]
        (m["proj1"] / rel_path).write_text(orig_text, encoding="utf-8")
        if rebuild:
            res = _run_v(label, ["build", "--workspace"])
            if m["is_forge"]:
                extra_fb_details[label].append(parse_forge_fallbacks("\n".join(p for p in (res.get("stderr") or "", res.get("stdout") or "") if p)))

    # 1. cold-build
    active_labels: list[str] = []
    for label, _, _ in variants:
        res = _run_v(label, ["build", "--workspace"])
        scenario_runs[label]["cold-build"].append(res)
        if summarize_timed_runs([res], check_fallbacks=variant_meta[label]["is_forge"])["status"] == "ok":
            active_labels.append(label)

    # 2. noop (interleaved)
    for r in range(noop_runs):
        for label in _order(active_labels, r):
            scenario_runs[label]["noop"].append(_run_v(label, ["build", "--workspace"]))

    # 3. second-checkout + explicit 1st & 2nd edits after worktree restore
    for label in active_labels:
        m = variant_meta[label]
        _copy_with_lock(src_dir, m["proj2"], shared_lock)
        res = _run_v(label, ["build", "--workspace"], use_two=True)
        scenario_runs[label]["second-checkout"].append(res)
        combined_paths = [m["tdir1"], m["tdir2"], *([m["fhome"]] if m["fhome"] is not None else [])]
        second_checkout_disk[label] = {
            "checkout1_target": measure_disk_usage(m["tdir1"]),
            "checkout2_target": measure_disk_usage(m["tdir2"]),
            "forge_home": measure_disk_usage(m["fhome"]) if m["fhome"] is not None else None,
            "combined": measure_disk_usage(combined_paths),
        }
        if summarize_timed_runs([res], check_fallbacks=m["is_forge"])["status"] == "ok":
            _apply_poquelin_body_edit(m["proj2"], orig_body_text, "wt-first-edit")
            res_e1 = _run_v(label, ["build", "--workspace"], use_two=True)
            scenario_runs[label]["edit-first-after-worktree"].append(res_e1)
            if summarize_timed_runs([res_e1], check_fallbacks=m["is_forge"])["status"] == "ok":
                _apply_poquelin_body_edit(m["proj2"], orig_body_text, "wt-second-edit")
                scenario_runs[label]["edit-second-after-worktree"].append(_run_v(label, ["build", "--workspace"], use_two=True))
        cleanup_directory(m["proj2"])
        cleanup_directory(m["tdir2"])

    def _run_edit_rounds(sc_name: str, n_runs: int, cargo_args: list[str], edit_fn: Any, rel_path: str, orig_text: str, *, sync_after: bool) -> None:
        for r in range(1, n_runs + 1):
            for label in active_labels:
                edit_fn(variant_meta[label]["proj1"], r)
            for label in _order(active_labels, r - 1):
                scenario_runs[label][sc_name].append(_run_v(label, cargo_args))
        for label in active_labels:
            _sync_reset(label, rel_path, orig_text, rebuild=sync_after)

    # 4-5. edit-build-body & edit-build-iface
    _run_edit_rounds("edit-build-body", edit_runs, ["build", "--workspace"], lambda p, r: _apply_poquelin_body_edit(p, orig_body_text, f"body-{r}"), POQUELIN_BODY_EDIT_REL_PATH, orig_body_text, sync_after=True)
    _run_edit_rounds("edit-build-iface", edit_runs, ["build", "--workspace"], lambda p, r: _apply_poquelin_iface_edit(p, orig_iface_text, r), POQUELIN_IFACE_EDIT_REL_PATH, orig_iface_text, sync_after=True)

    # 6-7. first-test-build & edit-test-build
    for label in active_labels:
        scenario_runs[label]["first-test-build"].append(_run_v(label, ["test", "--workspace", "--no-run"]))
    _run_edit_rounds("edit-test-build", test_edit_runs, ["test", "--workspace", "--no-run"], lambda p, r: _apply_poquelin_body_edit(p, orig_body_text, f"test-body-{r}"), POQUELIN_BODY_EDIT_REL_PATH, orig_body_text, sync_after=False)

    # 8. release + release binary sizes
    for label in active_labels:
        m = variant_meta[label]
        res = _run_v(label, ["build", "--release", "--workspace"])
        scenario_runs[label]["release"].append(res)
        if summarize_timed_runs([res], check_fallbacks=m["is_forge"])["status"] == "ok":
            for bin_name in POQUELIN_RELEASE_BINARIES:
                bpath = find_release_binary(m["tdir1"], preferred_name=bin_name)
                if bpath and bpath.is_file() and bpath.stem == bin_name:
                    release_bins[label][bin_name] = {"binary_size_bytes": bpath.stat().st_size, "stripped_size_bytes": stripped_size_bytes(bpath, strip_scratch)}
                else:
                    release_bins[label][bin_name] = {"binary_size_bytes": None, "stripped_size_bytes": None}

    results: dict[str, Any] = {}
    for label, _, plugin in variants:
        is_forge = plugin is not None
        sc_map: dict[str, Any] = {}
        for sc_name in POQUELIN_SCENARIOS:
            runs = scenario_runs[label][sc_name]
            if runs:
                sc_sum = summarize_timed_runs(runs, check_fallbacks=is_forge)
                if is_forge and sc_name in ("second-checkout", "edit-first-after-worktree", "edit-second-after-worktree"):
                    merged_st = merge_forge_store_stats([parse_forge_store_stats("\n".join(p for p in (r.get("stderr") or "", r.get("stdout") or "") if p)) for r in runs])
                    if merged_st["source"] != "none":
                        sc_sum["store_stats"] = merged_st
            else:
                reason = "skipped after second-checkout or prior worktree-edit failure" if (sc_name in ("edit-first-after-worktree", "edit-second-after-worktree") and label in active_labels) else "skipped after cold-build failure"
                sc_sum = _skipped_poquelin_scenario(reason)
            if sc_name == "second-checkout" and second_checkout_disk[label] is not None:
                sc_sum["disk"] = second_checkout_disk[label]
            sc_map[sc_name] = sc_sum
        results[label] = _finalize_scenario_variant(
            POQUELIN_SCENARIOS, sc_map, is_forge=is_forge, extra_fb=extra_fb_details[label],
            wall_key="wall_median_s", extra_fields={"release_binaries": release_bins[label]},
        )

    return {
        "status": "failed" if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")) else "ok",
        "repo_url": POQUELIN_REPO_URL, "ref": poquelin_ref or "HEAD", "toolchain": toolchain,
        "scenarios": list(POQUELIN_SCENARIOS),
        "config": {
            "noop_runs": noop_runs, "edit_runs": edit_runs, "test_edit_runs": test_edit_runs,
            "body_edit_file": POQUELIN_BODY_EDIT_REL_PATH, "iface_edit_file": POQUELIN_IFACE_EDIT_REL_PATH,
            "cargo_incremental": "profile-default",
        },
        "cargo": results["cargo"], "baseline": results["baseline"], "head": results["head"],
    }


def prepare_worktree_stress_workspace(dest_dir: Path) -> Path:
    """Create a deterministic, self-contained 3-crate workspace for worktree-stress."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "Cargo.toml").write_text(
        '[workspace]\nresolver = "2"\nmembers = ["crates/wt-core", "crates/wt-engine", "crates/wt-app"]\n\n'
        '[workspace.package]\nversion = "0.1.0"\nedition = "2021"\n\n'
        '[workspace.dependencies]\nregex = "1"\nserde = { version = "1", features = ["derive"] }\nserde_json = "1"\n\n'
        '[profile.dev]\ndebug = "line-tables-only"\nincremental = true\n',
        encoding="utf-8",
    )

    def _gen_lib_crate(name: str, mod_prefix: str, count: int, n_arms: int, mult: int, extra_deps: str, lib_tail: list[str]) -> None:
        src = dest_dir / "crates" / name / "src"
        src.mkdir(parents=True, exist_ok=True)
        (dest_dir / "crates" / name / "Cargo.toml").write_text(
            f'[package]\nname = "{name}"\nversion.workspace = true\nedition.workspace = true\n\n'
            f'[dependencies]\n{extra_deps}regex.workspace = true\nserde.workspace = true\nserde_json.workspace = true\n',
            encoding="utf-8",
        )
        mods = [f"{mod_prefix}{i:02d}" for i in range(count)]
        for idx, mod_name in enumerate(mods):
            arms = "\n".join(f"        {k} => acc.wrapping_mul({mult}).wrapping_add({(idx + 1) * (k + 3)}u64)," for k in range(n_arms))
            (src / f"{mod_name}.rs").write_text(
                f'use serde::{{Deserialize, Serialize}};\n'
                f'#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
                f'pub struct Rec{idx:02d} {{ pub id: u64, pub label: String, pub tags: Vec<String>, pub weight: i64 }}\n'
                f'#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
                f'pub enum Ev{idx:02d} {{ Created(Rec{idx:02d}), Deferred {{ after_ms: u64, reason: String }} }}\n'
                f'pub fn eval(seed: u64) -> u64 {{\n'
                f'    let rec = Rec{idx:02d} {{ id: seed ^ {idx + 1}u64, label: format!("{mod_name}-{{seed}}"), '
                f'tags: vec!["alpha".into(), format!("t{{}}", seed % {idx + 3})], weight: (seed as i64).wrapping_add({idx * 17}) }};\n'
                f'    let ev = if seed % 3 == 0 {{ Ev{idx:02d}::Created(rec.clone()) }} else {{ Ev{idx:02d}::Deferred {{ after_ms: (seed % 500) + {idx + 1}u64, reason: rec.label.clone() }} }};\n'
                f'    let enc = serde_json::to_string(&ev).unwrap_or_default();\n'
                f'    let dec: Option<Ev{idx:02d}> = serde_json::from_str(&enc).ok();\n'
                f'    let re = regex::Regex::new(r"[a-z]+[0-9]+").unwrap();\n'
                f'    let acc = enc.len() as u64 + re.find_iter(&enc).count() as u64 + if dec.is_some() {{ rec.id }} else {{ 0 }};\n'
                f'    match (seed ^ acc) % {n_arms} {{\n{arms}\n        _ => acc,\n    }}\n}}\n',
                encoding="utf-8",
            )
        (src / "lib.rs").write_text("\n".join([*(f"pub mod {m};" for m in mods), "", *lib_tail]) + "\n", encoding="utf-8")

    _gen_lib_crate(
        "wt-core", "m", 8, 16, 31, "",
        ["pub fn digest_all(seed: u64) -> u64 {", "    let mut acc = seed;", *(f"    acc = acc.wrapping_add(m{i:02d}::eval(acc));" for i in range(8)), "    acc", "}"],
    )
    _gen_lib_crate(
        "wt-engine", "s", 16, 24, 131, 'wt-core = { path = "../wt-core" }\n',
        [
            "pub fn engine_banner() -> String {", f"    {WORKTREE_STRESS_EDIT_NEEDLE}", "}", "",
            "pub fn run_engine(seed: u64) -> (String, u64) {",
            "    let mut acc = wt_core::digest_all(seed);",
            *(f"    acc = acc.wrapping_add(s{i:02d}::eval(acc));" for i in range(16)),
            "    (engine_banner(), acc)", "}",
        ],
    )
    app_src = dest_dir / "crates" / "wt-app" / "src"
    app_src.mkdir(parents=True, exist_ok=True)
    (dest_dir / "crates" / "wt-app" / "Cargo.toml").write_text(
        '[package]\nname = "wt-app"\nversion.workspace = true\nedition.workspace = true\n\n'
        '[dependencies]\nwt-core = { path = "../wt-core" }\nwt-engine = { path = "../wt-engine" }\n',
        encoding="utf-8",
    )
    (app_src / "main.rs").write_text(
        'fn main() { let (b, d) = wt_engine::run_engine(42); println!("{b} {d}"); }\n'
        '#[cfg(test)]\nmod tests {\n    #[test]\n    fn engine_smoke() {\n'
        '        let (b, d) = wt_engine::run_engine(7);\n        assert!(b.starts_with("wt-engine:"));\n        assert!(d > 0);\n    }\n}\n',
        encoding="utf-8",
    )
    return dest_dir


def _init_local_git_repo(repo_dir: Path) -> None:
    git_run(repo_dir, ["init", "-q"])
    git_run(repo_dir, ["config", "user.name", "forge-bench"])
    git_run(repo_dir, ["config", "user.email", "forge-bench@example.invalid"])
    git_run(repo_dir, ["add", "-A"])
    git_run(repo_dir, ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "worktree-stress baseline"])


def _add_detached_git_worktree(origin_repo: Path, wt_dir: Path) -> None:
    if wt_dir.exists():
        cleanup_directory(wt_dir)
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    git_run(origin_repo, ["worktree", "add", "--quiet", "--detach", str(wt_dir), "HEAD"])


def _remove_git_worktree(origin_repo: Path, wt_dir: Path) -> None:
    with contextlib.suppress(OSError):
        git_run(origin_repo, ["worktree", "remove", "--force", str(wt_dir)], check=False)
    if wt_dir.exists():
        cleanup_directory(wt_dir)
    with contextlib.suppress(OSError):
        git_run(origin_repo, ["worktree", "prune"], check=False)


def _apply_worktree_stress_edit(
    wt_dir: Path, rel_path: str, original_text: str, tag: str, *, needle: str | None = None
) -> None:
    if needle and original_text.count(needle) == 1:
        updated = original_text.replace(needle, f'format!("wt-engine: {{}}", "wt-engine-body-{tag}")', 1)
    else:
        updated = f'{original_text.rstrip()}\n#[allow(dead_code)]\nconst _FORGE_BENCH_WT_EDIT: &str = "{tag}";\n'
    (wt_dir / rel_path).write_text(updated, encoding="utf-8")


def _summarize_worktree_batch(
    batch: dict[str, Any], *, is_forge: bool, disk: dict[str, Any] | None = None
) -> dict[str, Any]:
    workers = list(batch.get("workers") or [])
    rss_info = dict(batch.get("rss") or {})
    if not workers:
        return {
            "status": "skipped", "parallel_workers": 0, "runs_total": 0, "runs_ok": 0, "runs_failed": 0,
            "wall_s": None, "wall_median_s": None, "worker_wall_s": [],
            "cpu_s": None, "cpu_median_s": None, "worker_cpu_s": [],
            "peak_rss_bytes": None, "peak_concurrent_rustc": 0, "peak_concurrent_procs": 0,
            "rss_samples": 0, "rss_sampler": rss_info.get("rss_sampler") or "none",
            "disk": disk, "store_stats": None,
            "fallbacks": 0, "whole_build_fallback": False, "fallback_details": _empty_fallback(), "error": None,
        }

    runs_ok = runs_failed = 0
    worker_walls: list[float] = []
    worker_cpus: list[float] = []
    fb_list: list[dict[str, Any]] = []
    st_list: list[dict[str, Any]] = []
    first_error: str | None = None

    for idx, w in enumerate(workers, start=1):
        combined_out = "\n".join(p for p in (w.get("stderr") or "", w.get("stdout") or "") if p)
        fb = parse_forge_fallbacks(combined_out) if is_forge else _empty_fallback()
        if is_forge:
            fb_list.append(fb)
            st_list.append(parse_forge_store_stats(combined_out))
        whole_fb = bool(fb.get("whole_build_fallback"))
        rc, timed_out = w.get("returncode"), bool(w.get("timed_out"))
        if rc == 0 and not timed_out and not whole_fb:
            runs_ok += 1
            if w.get("wall_s") is not None:
                worker_walls.append(round(max(0.0, float(w["wall_s"])), 4))
            if w.get("utime_s") is not None and w.get("stime_s") is not None:
                worker_cpus.append(round(max(0.0, float(w["utime_s"])) + max(0.0, float(w["stime_s"])), 4))
            elif w.get("cpu_s") is not None:
                worker_cpus.append(round(max(0.0, float(w["cpu_s"])), 4))
        else:
            runs_failed += 1
            if first_error is None:
                prefix = f"wt-{idx}: " if len(workers) > 1 else ""
                if whole_fb:
                    first_error = f"{prefix}whole-build LLVM fallback: {fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                elif timed_out:
                    first_error = f"{prefix}{extract_error_snippet(combined_out) or 'timed out'}"
                else:
                    first_error = f"{prefix}{extract_error_snippet(combined_out) or f'exit code {rc}'}"

    merged_fb = merge_fallback_details(fb_list) if is_forge else _empty_fallback()
    all_ok = runs_failed == 0
    batch_wall = round(max(0.0, float(batch.get("wall_s", 0.0))), 4) if all_ok else None
    total_cpu = round(sum(worker_cpus), 4) if (all_ok and worker_cpus) else None
    return {
        "status": "ok" if all_ok else "failed",
        "parallel_workers": len(workers), "runs_total": len(workers), "runs_ok": runs_ok, "runs_failed": runs_failed,
        "wall_s": batch_wall, "wall_median_s": batch_wall, "worker_wall_s": worker_walls,
        "cpu_s": total_cpu, "cpu_median_s": total_cpu, "worker_cpu_s": worker_cpus,
        "peak_rss_bytes": rss_info.get("peak_rss_bytes"),
        "peak_concurrent_rustc": int(rss_info.get("peak_concurrent_rustc") or 0),
        "peak_concurrent_procs": int(rss_info.get("peak_concurrent_procs") or 0),
        "rss_samples": int(rss_info.get("rss_samples") or 0),
        "rss_sampler": rss_info.get("rss_sampler") or "none",
        "disk": disk, "store_stats": merge_forge_store_stats(st_list) if is_forge else None,
        "fallbacks": merged_fb["count"],
        "whole_build_fallback": bool(merged_fb["whole_build_fallback"]),
        "fallback_details": merged_fb,
        "error": first_error,
    }


def _skipped_worktree_scenario(reason: str) -> dict[str, Any]:
    out = _summarize_worktree_batch({"wall_s": 0.0, "workers": [], "rss": {}}, is_forge=False)
    out["error"] = reason
    return out


def run_worktree_stress_suite(
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    stress_dir: str | None = None,
    edit_rel_path: str | None = None,
    worktree_count: int = DEFAULT_WORKTREE_STRESS_COUNT,
    cargo_args: list[str] | tuple[str, ...] | None = None,
    sample_interval_s: float = DEFAULT_RSS_SAMPLE_INTERVAL_S,
    timeout: int = 1200,
) -> dict[str, Any]:
    """Run the 3-way multi-worktree parallel & first-edit stress benchmark suite."""
    base_env = clean_base_env()
    for var in ("CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"):
        base_env.pop(var, None)
    variants, cargo_bin, skip_reason = _resolve_forge_variants(toolchain, baseline, head, base_env)
    if skip_reason:
        return {"status": "skipped", "reason": skip_reason}

    worktree_count = validate_worktree_count(int(worktree_count))
    cargo_cmd_args = list(cargo_args) if cargo_args else list(DEFAULT_WORKTREE_STRESS_CARGO_ARGS)
    sample_interval_s = max(0.01, float(sample_interval_s))

    suite_work = work_dir / "suite-worktree-stress"
    suite_work.mkdir(parents=True, exist_ok=True)
    origin_repo = suite_work / "origin-repo"
    if origin_repo.exists():
        cleanup_directory(origin_repo)

    if stress_dir:
        src_p = Path(stress_dir).expanduser().resolve()
        if not src_p.is_dir():
            return {"status": "error", "error": f"worktree-stress dir does not exist: {src_p}"}
        copy_project_tree(src_p, origin_repo, ignore_names=(".git",), ignore_root_only=("target",))
        fixture_kind = f"custom:{src_p.name}"
        if edit_rel_path:
            resolved_edit_rel = edit_rel_path
        else:
            leaf = find_leaf_rs_file(origin_repo)
            if not leaf:
                return {"status": "error", "error": f"no editable .rs file found in {src_p}"}
            resolved_edit_rel = leaf.relative_to(origin_repo).as_posix()
        edit_needle = None
    else:
        prepare_worktree_stress_workspace(origin_repo)
        fixture_kind = "builtin-3crate"
        resolved_edit_rel = edit_rel_path or WORKTREE_STRESS_EDIT_REL_PATH
        edit_needle = WORKTREE_STRESS_EDIT_NEEDLE if resolved_edit_rel == WORKTREE_STRESS_EDIT_REL_PATH else None

    edit_target_file = origin_repo / resolved_edit_rel
    if not edit_target_file.is_file():
        return {"status": "error", "error": f"worktree-stress edit target not found: {resolved_edit_rel}"}
    orig_edit_text = edit_target_file.read_text(encoding="utf-8", errors="replace")
    if edit_needle and orig_edit_text.count(edit_needle) != 1:
        return {"status": "error", "error": f"edit anchor not found uniquely in {resolved_edit_rel}"}

    fetch_res = run_timed([cargo_bin, f"+{toolchain}", "fetch", "-q"], cwd=origin_repo, env=base_env, timeout=timeout)
    if fetch_res.get("returncode") != 0 or fetch_res.get("timed_out"):
        msg = (fetch_res.get("stderr") or fetch_res.get("stdout") or "").strip()[:300]
        return {"status": "error", "error": f"worktree-stress cargo fetch failed (returncode={fetch_res.get('returncode')}, timed_out={fetch_res.get('timed_out')}): {msg}"}
    _init_local_git_repo(origin_repo)

    results: dict[str, Any] = {}
    for label, prefix_cmd, plugin in variants:
        is_forge = plugin is not None
        fhome = (suite_work / f"forge-home-{label}").resolve() if is_forge else None
        fstore = (fhome / "store") if fhome is not None else None
        forge_extra = {"FORGE_NATIVE_CACHE": "1", "FORGE_VERBOSE": "1"} if is_forge else None

        def _make_env(tdir: Path) -> dict[str, str]:
            return _prepare_variant_env(base_env, tdir, fhome=fhome, fstore=fstore, plugin=plugin, extra=forge_extra)

        wt_dirs = [suite_work / f"wt-{label}-{i}" for i in range(1, worktree_count + 1)]
        tdirs = [suite_work / f"target-{label}-wt{i}" for i in range(1, worktree_count + 1)]
        wt_fresh, tdir_fresh = suite_work / f"wt-{label}-fresh", suite_work / f"target-{label}-fresh"
        sc_map: dict[str, dict[str, Any]] = {}

        def _run_batch(pairs: list[tuple[Path, Path, str]], disk_mode: str | None = None) -> dict[str, Any]:
            specs = [{"cmd": prefix_cmd + cargo_cmd_args, "cwd": w, "env": _make_env(t), "label": lbl} for w, t, lbl in pairs]
            batch = run_parallel_timed(specs, timeout=timeout, sample_interval_s=sample_interval_s)
            disk = None
            if disk_mode == "parallel":
                disk = {
                    "worktree_targets": [measure_disk_usage(t) for t in tdirs],
                    "targets_combined": measure_disk_usage(tdirs),
                    "forge_home": measure_disk_usage(fhome) if fhome is not None else None,
                    "combined": measure_disk_usage([*tdirs, *([fhome] if fhome is not None else [])]),
                }
            elif disk_mode == "fresh":
                disk = {
                    "checkout_target": measure_disk_usage(tdir_fresh),
                    "forge_home": measure_disk_usage(fhome) if fhome is not None else None,
                    "combined": measure_disk_usage([tdir_fresh, *([fhome] if fhome is not None else [])]),
                }
            return _summarize_worktree_batch(batch, is_forge=is_forge, disk=disk)

        try:
            for wt_d in wt_dirs:
                _add_detached_git_worktree(origin_repo, wt_d)
            par_pairs = [(w, t, f"wt-{i}") for i, (w, t) in enumerate(zip(wt_dirs, tdirs), start=1)]
            sc_cold = _run_batch(par_pairs, "parallel")
            sc_map["parallel-4wt-cold"] = sc_cold

            if sc_cold["status"] == "ok":
                for idx, wt_d in enumerate(wt_dirs, start=1):
                    _apply_worktree_stress_edit(wt_d, resolved_edit_rel, orig_edit_text, f"div-{label}-{idx}", needle=edit_needle)
                sc_map["parallel-4wt-divergent-edits"] = _run_batch(par_pairs, "parallel")
            else:
                sc_map["parallel-4wt-divergent-edits"] = _skipped_worktree_scenario("skipped after parallel-4wt-cold failure")

            for wt_d in wt_dirs:
                _remove_git_worktree(origin_repo, wt_d)
            for t_d in tdirs:
                cleanup_directory(t_d)

            if sc_cold["status"] == "ok":
                _add_detached_git_worktree(origin_repo, wt_fresh)
                sc_second = _run_batch([(wt_fresh, tdir_fresh, "fresh")], "fresh")
            else:
                sc_second = _skipped_worktree_scenario("skipped after parallel-4wt-cold failure")
            sc_map["second-checkout"] = sc_second

            if sc_second["status"] == "ok":
                _apply_worktree_stress_edit(wt_fresh, resolved_edit_rel, orig_edit_text, f"wt-first-{label}", needle=edit_needle)
                sc_e1 = _run_batch([(wt_fresh, tdir_fresh, "edit-1")])
            else:
                sc_e1 = _skipped_worktree_scenario("skipped after second-checkout failure")
            sc_map["edit-first-after-worktree"] = sc_e1

            if sc_e1["status"] == "ok":
                _apply_worktree_stress_edit(wt_fresh, resolved_edit_rel, orig_edit_text, f"wt-second-{label}", needle=edit_needle)
                sc_map["edit-second-after-worktree"] = _run_batch([(wt_fresh, tdir_fresh, "edit-2")])
            else:
                sc_map["edit-second-after-worktree"] = _skipped_worktree_scenario("skipped after edit-first-after-worktree failure")
        finally:
            for wt_d in (*wt_dirs, wt_fresh):
                _remove_git_worktree(origin_repo, wt_d)
            for t_d in (*tdirs, tdir_fresh):
                cleanup_directory(t_d)
            if fhome is not None:
                cleanup_directory(fhome)

        results[label] = _finalize_scenario_variant(WORKTREE_STRESS_SCENARIOS, sc_map, is_forge=is_forge, wall_key="wall_s")

    return {
        "status": "failed" if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")) else "ok",
        "fixture": fixture_kind, "toolchain": toolchain,
        "scenarios": list(WORKTREE_STRESS_SCENARIOS),
        "config": {
            "worktree_count": worktree_count, "cargo_args": cargo_cmd_args,
            "edit_file": resolved_edit_rel, "rss_sample_ms": round(sample_interval_s * 1000.0, 2),
            "cargo_incremental": "profile-default",
        },
        "cargo": results["cargo"], "baseline": results["baseline"], "head": results["head"],
    }


# ---------------------------------------------------------------------------
# Suite 5: top500 (crates.io top N crates, sharded, resumable, rolling cleanup)
# ---------------------------------------------------------------------------


def fetch_top_crates(count: int, *, cache_path: Path | None = None) -> list[dict[str, Any]]:
    """Fetch top-N crates by downloads from crates.io (with polite User-Agent & caching)."""
    if cache_path and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= count:
            return cached[:count]
    crates: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_page = 100
    pages = math.ceil(count / per_page) + 1
    for page in range(1, pages + 1):
        if len(crates) >= count:
            break
        req = urllib.request.Request(
            f"https://crates.io/api/v1/crates?sort=downloads&per_page={per_page}&page={page}",
            headers={"User-Agent": CRATES_IO_USER_AGENT, "Accept": "application/json"},
        )
        payload = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                if attempt == 3:
                    raise RuntimeError(f"failed to fetch crates.io page {page}: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
        if not payload or not payload.get("crates"):
            break
        for c in payload["crates"]:
            name = c.get("id") or c.get("name")
            version = c.get("max_stable_version") or c.get("newest_version") or c.get("max_version")
            if not name or not version or name in seen:
                continue
            seen.add(name)
            crates.append({"rank": len(crates) + 1, "name": name, "version": version, "downloads": c.get("downloads", 0)})
            if len(crates) >= count:
                break
        if page < pages and len(crates) < count:
            time.sleep(1.05)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(crates, indent=2) + "\n", encoding="utf-8")
    return crates[:count]


def aggregate_top500_results(crate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-crate top500 measurements into headline stats & diffs."""
    total_tested = len(crate_rows)
    host_compat = [r for r in crate_rows if r.get("status") != "skipped_host"]

    def _passed(sd: dict[str, Any] | None) -> bool:
        return bool(sd and sd.get("passed") and not sd.get("whole_build_fallback"))

    def _side_stats(side: str) -> dict[str, Any]:
        passed = [r for r in host_compat if _passed(r.get(side))]
        denom = len(host_compat)
        return {
            "passed": len(passed),
            "failed": denom - len(passed),
            "pass_rate_pct": round(100.0 * len(passed) / denom, 2) if denom else 0.0,
            "zero_fallback_passed": sum(1 for r in passed if int((r.get(side) or {}).get("fallbacks", 0)) == 0),
            "total_fallbacks": sum(int((r.get(side) or {}).get("fallbacks", 0)) for r in host_compat),
        }

    newly_fixed, fallback_fixed, regressed = [], [], []
    cargo_walls, base_walls, head_walls, sp_cargo, sp_base = [], [], [], [], []
    for r in host_compat:
        b, h, c = r.get("baseline") or {}, r.get("head") or {}, r.get("cargo") or {}
        b_pass, h_pass = _passed(b), _passed(h)
        b_fb, h_fb = int(b.get("fallbacks", 0)), int(h.get("fallbacks", 0))
        ident = {"name": r["name"], "version": r["version"], "rank": r.get("rank")}
        if not b_pass and h_pass:
            newly_fixed.append(ident)
        elif b_pass and h_pass and h_fb < b_fb:
            fallback_fixed.append({**ident, "baseline_fallbacks": b_fb, "head_fallbacks": h_fb})
        if b_pass and not h_pass:
            regressed.append({**ident, "kind": "build_failed", "error": h.get("error")})
        elif b_pass and h_pass and h_fb > b_fb:
            regressed.append({**ident, "kind": "new_fallback", "baseline_fallbacks": b_fb, "head_fallbacks": h_fb, "error": h.get("error")})
        cw, bw, hw = c.get("wall_s"), b.get("wall_s"), h.get("wall_s")
        if b_pass and h_pass and cw and bw and hw and cw > 0 and bw > 0 and hw > 0:
            cargo_walls.append(float(cw))
            base_walls.append(float(bw))
            head_walls.append(float(hw))
            sp_cargo.append(float(cw) / float(hw))
            sp_base.append(float(bw) / float(hw))

    return {
        "total_tested": total_tested, "host_compatible": len(host_compat), "skipped_host": total_tested - len(host_compat),
        "baseline": _side_stats("baseline"), "head": _side_stats("head"),
        "newly_fixed": newly_fixed, "fallback_fixed": fallback_fixed, "regressed": regressed,
        "common_passed_count": len(head_walls),
        "cargo_total_wall_s": round(sum(cargo_walls), 3),
        "baseline_total_wall_s": round(sum(base_walls), 3),
        "head_total_wall_s": round(sum(head_walls), 3),
        "aggregate_speedup_vs_cargo": round(sum(cargo_walls) / sum(head_walls), 3) if head_walls else None,
        "aggregate_speedup_vs_baseline": round(sum(base_walls) / sum(head_walls), 3) if head_walls else None,
        "median_speedup_vs_cargo": round(statistics.median(sp_cargo), 3) if sp_cargo else None,
        "median_speedup_vs_baseline": round(statistics.median(sp_base), 3) if sp_base else None,
    }


def run_top500_suite(
    work_dir: Path,
    toolchain: str,
    baseline: dict[str, Any],
    head: dict[str, Any],
    *,
    top_n: int = DEFAULT_TOP_CRATES,
    shard: tuple[int, int] | None = None,
    cache_path: Path | None = None,
    crate_timeout: int = DEFAULT_CRATE_TIMEOUT,
    resume_path: Path | None = None,
    time_budget_s: int | None = None,
) -> dict[str, Any]:
    suite_start = time.monotonic()
    base_plugin, head_plugin = resolve_plugin_for_tc(baseline, toolchain), resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {"status": "skipped", "reason": f"missing Forge plugin for toolchain {toolchain}", "crates": [], "summary": aggregate_top500_results([])}

    all_crates = fetch_top_crates(top_n, cache_path=cache_path)
    selected = shard_items(all_crates, shard[0], shard[1]) if shard else all_crates
    resumed: dict[tuple[str, str], dict[str, Any]] = {}
    if resume_path and resume_path.is_file():
        for line in resume_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                with contextlib.suppress(json.JSONDecodeError):
                    rec = json.loads(line)
                    if "name" in rec and "version" in rec:
                        resumed[(rec["name"], rec["version"])] = rec

    top_work = work_dir / "suite-top500"
    cargo_home = top_work / "cargo-home"
    cargo_home.mkdir(parents=True, exist_ok=True)
    base_env = clean_base_env({"CARGO_HOME": str(cargo_home)})
    cargo_bin = _resolve_cargo_tool("cargo", base_env)

    rows: list[dict[str, Any]] = []
    budget_exhausted = False
    if resume_path:
        resume_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(selected):
        name, version = item["name"], item["version"]
        if (name, version) in resumed:
            rows.append(resumed[(name, version)])
            continue
        if time_budget_s and time_budget_s > 0:
            elapsed = time.monotonic() - suite_start
            if elapsed >= time_budget_s or (rows and elapsed + 5 * crate_timeout > time_budget_s):
                budget_exhausted = True
                break

        crate_dir = top_work / "harness" / re.sub(r"[^A-Za-z0-9._-]", "_", f"{name}-{version}")
        try:
            (crate_dir / "src").mkdir(parents=True, exist_ok=True)
            (crate_dir / "Cargo.toml").write_text(
                f'[package]\nname = "forge_bench_harness"\nversion = "0.1.0"\nedition = "2021"\n\n'
                f'[dependencies]\n"{name}" = "={version}"\n\n[workspace]\n', encoding="utf-8",
            )
            (crate_dir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            if run_timed([cargo_bin, f"+{toolchain}", "generate-lockfile"], cwd=crate_dir, env=base_env, timeout=crate_timeout)["returncode"] == 0:
                run_timed([cargo_bin, f"+{toolchain}", "fetch"], cwd=crate_dir, env=base_env, timeout=crate_timeout)

            c_target = crate_dir / "target-cargo"
            c_env = _prepare_variant_env(base_env, c_target, bdir=crate_dir / "build-cargo")
            c_res = run_timed([cargo_bin, f"+{toolchain}", "build", "--release"], cwd=crate_dir, env=c_env, timeout=crate_timeout)
            cleanup_directory(c_target)

            if c_res["returncode"] != 0:
                rec: dict[str, Any] = {
                    "rank": item.get("rank"), "name": name, "version": version, "status": "skipped_host",
                    "cargo": {"passed": False, "wall_s": round(c_res["wall_s"], 4), "timed_out": c_res["timed_out"], "error": extract_error_snippet(c_res["stderr"] or c_res["stdout"])},
                    "baseline": None, "head": None,
                }
            else:
                rec = {
                    "rank": item.get("rank"), "name": name, "version": version, "status": "tested",
                    "cargo": {"passed": True, "wall_s": round(c_res["wall_s"], 4), "timed_out": False, "error": None},
                }
                sides = (("baseline", baseline, base_plugin), ("head", head, head_plugin)) if (idx % 2 == 0) else (("head", head, head_plugin), ("baseline", baseline, base_plugin))
                for side, bundle, plugin in sides:
                    s_target, s_home, s_store = crate_dir / f"target-{side}", crate_dir / f"forge-home-{side}", crate_dir / f"forge-store-{side}"
                    s_env = _prepare_variant_env(base_env, s_target, bdir=crate_dir / f"build-{side}", fhome=s_home, fstore=s_store, plugin=plugin)
                    s_res = run_timed([str(bundle["forge_bin"]), f"+{toolchain}", "build", "--release"], cwd=crate_dir, env=s_env, timeout=crate_timeout)
                    passed, fb, err_txt = _inspect_build_run(s_res, is_forge=True)
                    if passed and fb["count"] > 0:
                        err_txt = "; ".join(f"{c['crate']}: {c['reason']}" for c in fb["crates"][:4]) or fb.get("whole_build_reason")
                    rec[side] = {
                        "passed": passed, "whole_build_fallback": bool(fb.get("whole_build_fallback")),
                        "wall_s": round(s_res["wall_s"], 4), "timed_out": s_res["timed_out"],
                        "fallbacks": fb["count"], "fallback_crates": [c["crate"] for c in fb["crates"]], "error": err_txt,
                    }
                    for p in (s_target, s_store, s_home):
                        cleanup_directory(p)

            rows.append(rec)
            if resume_path:
                with open(resume_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
        finally:
            cleanup_directory(crate_dir)

    return {
        "status": "ok", "toolchain": toolchain, "top_n": top_n,
        "shard": f"{shard[0]}/{shard[1]}" if shard else None,
        "budget_exhausted": budget_exhausted, "planned_crates": len(selected), "completed_crates": len(rows),
        "crates": rows, "summary": aggregate_top500_results(rows),
    }


# ---------------------------------------------------------------------------
# Regression analysis & report merging
# ---------------------------------------------------------------------------


def pct_delta(head_val: float | int | None, base_val: float | int | None) -> float | None:
    if head_val is None or base_val is None or base_val == 0:
        return None
    return ((float(head_val) - float(base_val)) / float(base_val)) * 100.0


def _side_build_ok(side: dict[str, Any] | None) -> bool:
    return bool(side) and side.get("status") == "ok" and not side.get("whole_build_fallback")


def _side_status_label(side: dict[str, Any] | None) -> str:
    if not side:
        return "failed"
    return "whole_build_fallback" if side.get("whole_build_fallback") else str(side.get("status") or "failed")


def _has_blocking_regressions(regressions: list[dict[str, Any]] | None) -> bool:
    return any(r.get("severity") not in ("external_failure", "noise", "info") for r in (regressions or ()))


def _resolve_precision_thresholds(
    report: dict[str, Any],
    max_regression_pct: float,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> tuple[float, float, float]:
    max_reg = validate_max_regression_pct(max_regression_pct)
    cfg = report.get("config") or {}
    raw_ir = float(cfg.get("max_ir_regression_pct", DEFAULT_MAX_IR_REGRESSION_PCT)) if max_ir_regression_pct is None else max_ir_regression_pct
    effective_ir = min(max_reg, validate_max_regression_pct(raw_ir))
    raw_floor_ms = float(cfg.get("abs_noise_floor_ms", DEFAULT_ABS_NOISE_FLOOR_MS)) if abs_noise_floor_s is None else float(abs_noise_floor_s) * 1000.0
    return max_reg, effective_ir, validate_noise_floor_ms(raw_floor_ms) / 1000.0


def _report_target_blocks(report: dict[str, Any], default_target: str = "default") -> dict[str, dict[str, Any]]:
    if report.get("targets"):
        return report["targets"]
    tgt = (report.get("host") or {}).get("target", default_target)
    return {tgt: {"host": report.get("host", {}), "suites": report.get("suites", {})}}


def analyze_report_findings(
    report: dict[str, Any],
    max_regression_pct: float,
    *,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect all suites and return (regressions, noisy_deltas)."""
    max_reg, ir_threshold, noise_floor_s = _resolve_precision_thresholds(
        report, max_regression_pct, max_ir_regression_pct=max_ir_regression_pct, abs_noise_floor_s=abs_noise_floor_s,
    )
    regressions: list[dict[str, Any]] = []
    noisy_deltas: list[dict[str, Any]] = []

    def _add(
        sink: list[dict[str, Any]], target: str, suite: str, metric: str,
        baseline: Any, head: Any, severity: str, detail: str,
        *, delta_pct: float | None = None, stats: dict[str, Any] | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "target": target, "suite": suite, "metric": metric,
            "baseline": baseline, "head": head, "delta_pct": delta_pct,
            "severity": severity, "detail": detail,
        }
        if stats is not None:
            item["stats"] = stats
        sink.append(item)

    def _record_build_failure(
        target: str, suite: str, metric: str,
        c_ok: bool, b_ok: bool,
        c_obj: dict[str, Any], b_obj: dict[str, Any], h_obj: dict[str, Any],
        default_msg: str, *, head_st: str | None = None, base_st: str | None = None, failed_ctx: str = "build failed",
    ) -> None:
        h_lbl = head_st if head_st is not None else _side_status_label(h_obj)
        b_lbl = base_st if base_st is not None else _side_status_label(b_obj)
        h_err = h_obj.get("error") or default_msg
        if b_ok:
            _add(regressions, target, suite, metric, "ok", h_lbl, "failure", h_err)
        elif c_ok:
            _add(regressions, target, suite, metric, b_lbl, h_lbl, "failure", f"head {failed_ctx} (cargo succeeded): {h_err}")
        else:
            _add(regressions, target, suite, f"{metric} (cargo + head failed)", b_lbl, h_lbl, "external_failure", f"cargo + head failed: {h_obj.get('error') or c_obj.get('error') or default_msg}")

    def _check_fallback_increase(target: str, suite: str, metric: str, b_obj: dict[str, Any], h_obj: dict[str, Any]) -> None:
        b_fb, h_fb = int(b_obj.get("fallbacks", 0)), int(h_obj.get("fallbacks", 0))
        if h_fb > b_fb:
            _add(regressions, target, suite, metric, b_fb, h_fb, "regression", f"fallbacks increased {b_fb} -> {h_fb}")

    def _check_deterministic(
        target: str, suite: str, metric: str, base_val: float | int | None, head_val: float | int | None,
        *, threshold: float = max_reg, kind_note: str | None = None,
    ) -> None:
        d = pct_delta(head_val, base_val)
        if d is not None and d > threshold:
            suffix = f" ({kind_note})" if kind_note else ""
            _add(regressions, target, suite, metric, base_val, head_val, "regression", f"+{d:.2f}% exceeds {threshold:.1f}% threshold{suffix}", delta_pct=round(d, 2))

    def _check_timing(
        target: str, suite: str, metric: str, base_val: float | int | None, head_val: float | int | None,
        *, base_samples: list[float] | None = None, head_samples: list[float] | None = None, extra_note: str | None = None,
    ) -> None:
        if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
            cmp = compare_timing_samples(base_samples, head_samples, max_regression_pct=max_reg, abs_noise_floor_s=noise_floor_s)
            if not cmp or not cmp["above_threshold"]:
                return
            d = cmp["delta_pct"]
            if cmp["is_regression"]:
                stat_parts = [
                    *([] if cmp.get("mwu_p") is None else [f"MWU p={cmp['mwu_p']:.4f}"]),
                    *([] if cmp.get("wilcoxon_p") is None else [f"Wilcoxon p={cmp['wilcoxon_p']:.4f}"]),
                    *([] if not cmp.get("total_pairs") else [f"{cmp['slower_rounds']}/{cmp['total_pairs']} rounds slower"]),
                    *([] if not extra_note else [extra_note]),
                ]
                stat_str = f" ({', '.join(stat_parts)})" if stat_parts else ""
                _add(regressions, target, suite, metric, cmp["base_median_s"], cmp["head_median_s"], "regression", f"+{d:.2f}% exceeds {max_reg:.1f}% threshold{stat_str}", delta_pct=d, stats=cmp)
            else:
                reason = cmp.get("filter_reason") or "filtered as statistically insignificant"
                _add(noisy_deltas, target, suite, metric, cmp["base_median_s"], cmp["head_median_s"], "noise", f"{reason}; {extra_note}" if extra_note else reason, delta_pct=d, stats=cmp)
            return

        d = pct_delta(head_val, base_val)
        if d is not None and d > max_reg:
            abs_delta_s = float(head_val) - float(base_val)
            if noise_floor_s > 0.0 and abs_delta_s < noise_floor_s:
                reason = f"abs delta +{abs_delta_s * 1000:.2f} ms < {noise_floor_s * 1000:.1f} ms noise floor"
                _add(noisy_deltas, target, suite, metric, base_val, head_val, "noise", f"{reason}; {extra_note}" if extra_note else reason, delta_pct=round(d, 2))
            else:
                suffix = f" ({extra_note})" if extra_note else ""
                _add(regressions, target, suite, metric, base_val, head_val, "regression", f"+{d:.2f}% exceeds {max_reg:.1f}% threshold{suffix}", delta_pct=round(d, 2))

    def _check_compute_runtime(target: str, suite: str, prefix: str, b: dict[str, Any], h: dict[str, Any]) -> None:
        b_ir, h_ir = b.get("cachegrind_ir"), h.get("cachegrind_ir")
        ir_note: str | None = None
        if b_ir is not None and h_ir is not None and b_ir > 0:
            if (ir_d := pct_delta(h_ir, b_ir)) is not None:
                ir_note = f"Ir {ir_d:+.2f}%"
            _check_deterministic(target, suite, f"{prefix}instructions (Ir)", b_ir, h_ir, threshold=ir_threshold, kind_note="deterministic Cachegrind Ir")
        elif b_ir is not None and b_ir > 0 and h_ir is None and "timeout" in str(h.get("cachegrind_error") or "").lower():
            _add(regressions, target, suite, f"{prefix}instructions (Ir)", b_ir, "timeout", "regression", f"head timed out under Cachegrind while baseline completed ({h.get('cachegrind_error')})")

        b_cpu, h_cpu = b.get("runtime_cpu_median_s"), h.get("runtime_cpu_median_s")
        if b_cpu is not None and h_cpu is not None and float(b_cpu) > 0.0 and float(h_cpu) > 0.0:
            _check_timing(target, suite, f"{prefix}runtime (CPU)", b_cpu, h_cpu, base_samples=b.get("runtime_cpu_samples_s"), head_samples=h.get("runtime_cpu_samples_s"), extra_note=ir_note)
            wall_d, cpu_d = pct_delta(h.get("runtime_median_s"), b.get("runtime_median_s")), pct_delta(h_cpu, b_cpu)
            if wall_d is not None and wall_d > max_reg and cpu_d is not None and cpu_d <= max_reg:
                reason = f"CPU time delta {cpu_d:+.2f}% within {max_reg:.1f}% threshold (wall jitter / VM CPU steal)"
                _add(noisy_deltas, target, suite, f"{prefix}runtime (wall)", b.get("runtime_median_s"), h.get("runtime_median_s"), "noise", f"{reason}; {ir_note}" if ir_note else reason, delta_pct=round(wall_d, 2))
        else:
            _check_timing(target, suite, f"{prefix}runtime", b.get("runtime_median_s"), h.get("runtime_median_s"), base_samples=b.get("runtime_samples_s"), head_samples=h.get("runtime_samples_s"), extra_note=ir_note)

    def _iter_scenario_suite(target: str, suite: str, sc_names: tuple[str, ...], sdata: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], bool, bool]]:
        c, b, h = sdata.get("cargo") or {}, sdata.get("baseline") or {}, sdata.get("head") or {}
        c_scs, b_scs, h_scs = c.get("scenarios") or {}, b.get("scenarios") or {}, h.get("scenarios") or {}
        recorded_fail = False
        for sc_name in sc_names:
            c_sc, b_sc, h_sc = c_scs.get(sc_name) or {}, b_scs.get(sc_name) or {}, h_scs.get(sc_name) or {}
            if not (c_sc or b_sc or h_sc):
                continue
            c_ok, b_ok, h_ok = _side_build_ok(c_sc), _side_build_ok(b_sc), _side_build_ok(h_sc)
            if h_sc and not h_ok:
                if not (h_sc.get("status") == "skipped" and recorded_fail):
                    recorded_fail = True
                    _record_build_failure(target, suite, sc_name, c_ok, b_ok, c_sc, b_sc, h_sc, f"{suite} {sc_name} failed", failed_ctx=f"{sc_name} failed")
            yield sc_name, c_sc, b_sc, h_sc, b_ok, h_ok
        c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
        if not h_ok and not recorded_fail:
            _record_build_failure(target, suite, "build", c_ok, b_ok, c, b, h, f"{suite} build failed")
        if b_ok and h_ok:
            _check_fallback_increase(target, suite, "LLVM fallbacks", b, h)

    for target, tblock in _report_target_blocks(report).items():
        suites = tblock.get("suites", {})
        for sname, sdata in suites.items():
            if isinstance(sdata, dict) and sdata.get("status") == "error":
                _add(regressions, target, sname, "suite execution", "ok", "error", "failure", sdata.get("error") or "unexpected suite error")

        # 1. programs
        prog = suites.get("programs")
        if prog and prog.get("status") not in ("skipped", "error"):
            for row in prog.get("programs", []):
                name, c, b, h = row["name"], row.get("cargo") or {}, row.get("baseline") or {}, row.get("head") or {}
                c_ok, b_ok, h_ok = bool(c.get("compiled")), bool(b.get("compiled")), bool(h.get("compiled"))
                if not h_ok:
                    _record_build_failure(target, "programs", f"{name} compile", c_ok, b_ok, c, b, h, "compile failed", head_st="failed", base_st="ok" if b_ok else "failed", failed_ctx="compile failed")
                if b_ok and h_ok:
                    if b.get("output_matches_cargo") and not h.get("output_matches_cargo"):
                        _add(regressions, target, "programs", f"{name} stdout", "identical", "mismatch", "failure", h.get("runtime_error") or "stdout differs from cargo")
                    if b.get("runtime_error") is None and h.get("runtime_error") is None:
                        _check_compute_runtime(target, "programs", f"{name} ", b, h)
                    _check_timing(target, "programs", f"{name} compile time", b.get("compile_wall_s"), h.get("compile_wall_s"))
                    _check_deterministic(target, "programs", f"{name} binary size", b.get("binary_size_bytes"), h.get("binary_size_bytes"))

        # 1.5. kernels
        kernels = suites.get("kernels")
        if kernels and kernels.get("status") not in ("skipped", "error"):
            kbuild = kernels.get("build") or {}
            cb, bb, hb = kbuild.get("cargo") or {}, kbuild.get("baseline") or {}, kbuild.get("head") or {}
            c_ok, b_ok, h_ok = _side_build_ok(cb), _side_build_ok(bb), _side_build_ok(hb)
            if kbuild and not h_ok:
                _record_build_failure(target, "kernels", "build", c_ok, b_ok, cb, bb, hb, "kernels build failed")
            h_fb = int(hb.get("fallbacks", 0))
            if h_fb > 0 or bool(hb.get("whole_build_fallback")):
                _add(regressions, target, "kernels", "LLVM fallbacks", int(bb.get("fallbacks", 0)), h_fb, "failure", f"kernels requires 0 LLVM fallbacks (head had {h_fb})")
            if b_ok and h_ok:
                _check_deterministic(target, "kernels", "binary size", bb.get("binary_size_bytes"), hb.get("binary_size_bytes"))
            recorded_kfail = False
            build_allows_run, base_allows_run = (not kbuild) or h_ok, (not kbuild) or b_ok
            for row in kernels.get("kernels", []):
                kname, ck_v, bk_v, hk_v = row["name"], row.get("cargo") or {}, row.get("baseline") or {}, row.get("head") or {}
                if build_allows_run and hk_v.get("error"):
                    recorded_kfail = True
                    _add(regressions, target, "kernels", f"{kname} run", "ok" if not bk_v.get("error") else "error", "error", "external_failure" if ck_v.get("error") else "failure", str(hk_v["error"]))
                    continue
                if build_allows_run and hk_v.get("error") is None and ck_v.get("error") is None:
                    h_match = hk_v.get("checksum_matches_cargo")
                    if h_match is None and ck_v.get("checksum") is not None and hk_v.get("checksum") is not None:
                        h_match = hk_v["checksum"] == ck_v["checksum"]
                    if h_match is False:
                        recorded_kfail = True
                        _add(regressions, target, "kernels", f"{kname} checksum", bk_v.get("checksum") or ("identical" if bk_v.get("checksum_matches_cargo") else "mismatch"), hk_v.get("checksum") or "mismatch", "failure", f"checksum mismatch vs cargo ({hk_v.get('checksum')} != {ck_v.get('checksum')})")
                if base_allows_run and build_allows_run and bk_v.get("error") is None and hk_v.get("error") is None:
                    _check_timing(target, "kernels", f"{kname} runtime", bk_v.get("median_s"), hk_v.get("median_s"), base_samples=bk_v.get("samples_s"), head_samples=hk_v.get("samples_s"))
            if build_allows_run and kernels.get("all_checksums_identical") is False and not recorded_kfail:
                _add(regressions, target, "kernels", "checksums", "identical", "mismatch", "failure", f"checksum verification failed ({kernels.get('checksum_identical_count')}/{kernels.get('kernel_count')} identical)")

        # 2. Cargo projects
        for pname in CARGO_PROJECT_SUITES:
            sdata = suites.get(pname)
            if not sdata or sdata.get("status") in ("skipped", "error"):
                continue
            c, b, h = sdata.get("cargo") or {}, sdata.get("baseline") or {}, sdata.get("head") or {}
            c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
            if not h_ok:
                _record_build_failure(target, pname, "build", c_ok, b_ok, c, b, h, "build failed")
            if h_ok and c_ok and h.get("output_matches_cargo") is False:
                _add(regressions, target, pname, "stdout parity", "identical" if b.get("output_matches_cargo") else "mismatch", "mismatch", "failure", h.get("runtime_error") or "stdout differs from cargo")
            if b_ok and h_ok:
                _check_fallback_increase(target, pname, "LLVM fallbacks", b, h)
                _check_timing(target, pname, "cold build", b.get("cold_wall_s"), h.get("cold_wall_s"))
                _check_timing(target, pname, "warm rebuild", b.get("warm_wall_s"), h.get("warm_wall_s"))
                if b.get("runtime_error") is None and h.get("runtime_error") is None:
                    _check_compute_runtime(target, pname, "", b, h)
                _check_deterministic(target, pname, "binary size", b.get("binary_size_bytes"), h.get("binary_size_bytes"))

        # 2.5. shopify
        shopify = suites.get("shopify")
        if shopify and shopify.get("status") not in ("skipped", "error"):
            for row in shopify.get("profiles", []):
                prof, c, b, h = row["profile"], row.get("cargo") or {}, row.get("baseline") or {}, row.get("head") or {}
                c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
                if not h_ok:
                    _record_build_failure(target, "shopify", f"{prof} build", c_ok, b_ok, c, b, h, "shopify wasm build/run failed", failed_ctx="failed")
                if h_ok and c_ok and h.get("output_matches_cargo") is False:
                    mm = [m["detail"] for m in row.get("json_mismatches", []) if isinstance(m, dict) and m.get("variant") == "head" and m.get("detail")]
                    _add(regressions, target, "shopify", f"{prof} JSON stdout", "identical" if b.get("output_matches_cargo") else "mismatch", "mismatch", "failure", "; ".join(mm) or "JSON stdout differs from cargo")
                if h_ok:
                    for key, lim, label, desc in (
                        ("wasm_size_bytes", SHOPIFY_SIZE_LIMIT, f"{prof} wasm size limit", f"wasm size {{v:,}} B exceeds Shopify {SHOPIFY_SIZE_LIMIT // 1024} KB limit ({SHOPIFY_SIZE_LIMIT:,} B)"),
                        ("exec_200", SHOPIFY_INSTR_LIMIT, f"{prof} exec 200L limit", f"exec 200L {{v:,}} exceeds Shopify {SHOPIFY_INSTR_LIMIT:,} instruction limit"),
                    ):
                        val = h.get(key)
                        if val is not None and int(val) > lim:
                            v_i = int(val)
                            _add(regressions, target, "shopify", label, f"<= {lim:,}" if key == "exec_200" else f"<= {lim}", v_i, "failure", desc.format(v=v_i), delta_pct=round(((v_i - lim) / lim) * 100.0, 2) if lim > 0 else None)
                if b_ok and h_ok:
                    _check_fallback_increase(target, "shopify", f"{prof} LLVM fallbacks", b, h)
                    for key, label, note in (
                        ("wasm_size_bytes", f"{prof} wasm size", "deterministic Wasm size"),
                        ("static_instrs", f"{prof} static instrs", "deterministic Wasm static instructions"),
                        ("exec_3", f"{prof} exec 3L", "deterministic Wasm fuel"),
                        ("exec_50", f"{prof} exec 50L", "deterministic Wasm fuel"),
                        ("exec_200", f"{prof} exec 200L", "deterministic Wasm fuel"),
                    ):
                        _check_deterministic(target, "shopify", label, b.get(key), h.get(key), threshold=ir_threshold, kind_note=note)
                    _check_timing(target, "shopify", f"{prof} clean build", b.get("clean_wall_s"), h.get("clean_wall_s"))
                    _check_timing(target, "shopify", f"{prof} incr build", b.get("incr_wall_s"), h.get("incr_wall_s"))

        # 3.5. poquelin
        poq = suites.get("poquelin")
        if poq and poq.get("status") not in ("skipped", "error"):
            for sc_name, _c_sc, b_sc, h_sc, b_sc_ok, h_sc_ok in _iter_scenario_suite(target, "poquelin", POQUELIN_SCENARIOS, poq):
                if b_sc_ok and h_sc_ok:
                    _check_timing(target, "poquelin", f"{sc_name} (wall)", b_sc.get("wall_median_s"), h_sc.get("wall_median_s"), base_samples=b_sc.get("wall_samples_s"), head_samples=h_sc.get("wall_samples_s"))
            b, h = poq.get("baseline") or {}, poq.get("head") or {}
            if _side_build_ok(b) and _side_build_ok(h) and _side_build_ok((b.get("scenarios") or {}).get("release")) and _side_build_ok((h.get("scenarios") or {}).get("release")):
                for bin_name in POQUELIN_RELEASE_BINARIES:
                    _check_deterministic(target, "poquelin", f"{bin_name} binary size", ((b.get("release_binaries") or {}).get(bin_name) or {}).get("binary_size_bytes"), ((h.get("release_binaries") or {}).get(bin_name) or {}).get("binary_size_bytes"))

        # 3.6. worktree-stress
        wts = suites.get("worktree-stress")
        if wts and wts.get("status") not in ("skipped", "error"):
            wts_wall_pct = max(max_reg, WORKTREE_STRESS_WALL_REGRESSION_PCT)
            wts_wall_floor_s = max(noise_floor_s, WORKTREE_STRESS_WALL_NOISE_FLOOR_S)
            wts_rss_pct = max(max_reg, WORKTREE_STRESS_RSS_REGRESSION_PCT)

            def _check_wts_res(sc_metric: str, b_val: int | None, h_val: int | None, *, pct_thr: float = max_reg, floor_b: int = DEFAULT_RESOURCE_REGRESSION_FLOOR_BYTES, noisy_single: bool = False) -> None:
                if b_val is None or h_val is None or (int(h_val) - int(b_val)) < DEFAULT_RESOURCE_REGRESSION_FLOOR_BYTES:
                    return
                d = pct_delta(h_val, b_val)
                if d is None or d <= max_reg:
                    return
                if (int(h_val) - int(b_val)) >= floor_b and d > pct_thr:
                    _add(regressions, target, "worktree-stress", sc_metric, int(b_val), int(h_val), "regression", f"{sc_metric} increased {format_bytes(b_val)} -> {format_bytes(h_val)} ({d:+.1f}% > +{pct_thr:.1f}%)", delta_pct=round(d, 2))
                elif noisy_single:
                    _add(noisy_deltas, target, "worktree-stress", sc_metric, int(b_val), int(h_val), "noise", f"single-sample {sc_metric} jitter {format_bytes(b_val)} -> {format_bytes(h_val)} ({d:+.1f}%; threshold >+{pct_thr:.1f}% and >={format_bytes(floor_b)})", delta_pct=round(d, 2))

            for sc_name, _c_sc, b_sc, h_sc, b_sc_ok, h_sc_ok in _iter_scenario_suite(target, "worktree-stress", WORKTREE_STRESS_SCENARIOS, wts):
                if not (b_sc_ok and h_sc_ok):
                    continue
                bw = b_sc.get("wall_s") if b_sc.get("wall_s") is not None else b_sc.get("wall_median_s")
                hw = h_sc.get("wall_s") if h_sc.get("wall_s") is not None else h_sc.get("wall_median_s")
                if (d := pct_delta(hw, bw)) is not None and d > max_reg:
                    abs_d = float(hw) - float(bw)
                    if d > wts_wall_pct and abs_d >= wts_wall_floor_s:
                        _add(regressions, target, "worktree-stress", f"{sc_name} (wall)", bw, hw, "regression", f"+{d:.2f}% exceeds {wts_wall_pct:.1f}% single-sample threshold (+{abs_d:.3f}s)", delta_pct=round(d, 2))
                    else:
                        _add(noisy_deltas, target, "worktree-stress", f"{sc_name} (wall)", bw, hw, "noise", f"single-sample wall jitter (+{d:.2f}%, +{abs_d * 1000:.1f} ms; threshold >{wts_wall_pct:.1f}% and >={wts_wall_floor_s * 1000:.0f} ms)", delta_pct=round(d, 2))
                if sc_name in ("parallel-4wt-cold", "parallel-4wt-divergent-edits"):
                    _check_wts_res(f"{sc_name} (peak RSS)", b_sc.get("peak_rss_bytes"), h_sc.get("peak_rss_bytes"), pct_thr=wts_rss_pct, floor_b=WORKTREE_STRESS_RSS_FLOOR_BYTES, noisy_single=True)
                if sc_name in ("parallel-4wt-cold", "parallel-4wt-divergent-edits", "second-checkout"):
                    _check_wts_res(f"{sc_name} (combined disk)", ((b_sc.get("disk") or {}).get("combined") or {}).get("allocated_bytes"), ((h_sc.get("disk") or {}).get("combined") or {}).get("allocated_bytes"))

        # 4. top500
        top = suites.get("top500")
        if top and top.get("status") not in ("skipped", "error"):
            summary = top.get("summary") or aggregate_top500_results(top.get("crates", []))
            for reg in summary.get("regressed", []):
                _add(regressions, target, "top500", f"{reg['name']} {reg['version']}", "pass", reg.get("kind"), "failure" if reg.get("kind") == "build_failed" else "regression", reg.get("error") or reg.get("kind"))
            _check_timing(target, "top500", "aggregate build time", summary.get("baseline_total_wall_s"), summary.get("head_total_wall_s"))

    return regressions, noisy_deltas


def discover_merge_files(specs: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in specs:
        for part in raw.split(","):
            if not (p_str := part.strip()):
                continue
            p = Path(p_str)
            matches = sorted(p.rglob("*.json")) if p.is_dir() else ([p] if p.is_file() else sorted(Path(m) for m in glob.glob(p_str, recursive=True) if Path(m).is_file()))
            for m in matches:
                if (resolved := m.resolve()) not in seen:
                    seen.add(resolved)
                    files.append(resolved)
    return files


def merge_reports(
    paths: list[Path],
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    *,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> dict[str, Any]:
    """Merge multiple JSON outputs from parallel CI shards/jobs into one unified report."""
    max_regression_pct = validate_max_regression_pct(max_regression_pct)
    loaded: list[dict[str, Any]] = []
    for p in paths:
        with contextlib.suppress(OSError, json.JSONDecodeError):
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and ("suites" in obj or "targets" in obj):
                loaded.append(obj)
    if not loaded:
        raise ValueError("no valid benchmark JSON reports found to merge")

    refs = dict(loaded[0].get("refs", {}))
    config = dict(loaded[0].get("config", {}))
    config["max_regression_pct"] = max_regression_pct
    if max_ir_regression_pct is not None:
        config["max_ir_regression_pct"] = validate_max_regression_pct(max_ir_regression_pct)
    if abs_noise_floor_s is not None:
        config["abs_noise_floor_ms"] = validate_noise_floor_ms(abs_noise_floor_s * 1000.0)
    merged_compare: list[str] = []
    merged_cmp_tools: dict[str, dict[str, Any]] = {}
    merged_prec_tools: dict[str, dict[str, Any]] = {}
    targets: dict[str, dict[str, Any]] = {}

    def _merge_tools(dst: dict[str, dict[str, Any]], src: dict[str, Any] | None) -> None:
        if not isinstance(src, dict):
            return
        for name, info in src.items():
            if not isinstance(info, dict):
                continue
            prev = dst.get(name)
            if prev is None or (not prev.get("available") and info.get("available")):
                dst[name] = dict(info)
            elif not prev.get("version") and info.get("version"):
                dst[name] = {**prev, **{k: v for k, v in info.items() if v is not None}}

    def _ingest_target(tgt: str, host: dict[str, Any], suites_map: dict[str, Any], cmp_tools: Any, prec_tools: Any) -> None:
        entry = targets.setdefault(tgt, {"host": host, "suites": {}})
        if not entry["host"] and host:
            entry["host"] = host
        if isinstance(cmp_tools, dict) and cmp_tools:
            _merge_tools(entry.setdefault("comparison_tools", {}), cmp_tools)
        if isinstance(prec_tools, dict) and prec_tools:
            _merge_tools(entry.setdefault("precision_tools", {}), prec_tools)
        for sname, sdata in suites_map.items():
            if sname == "top500":
                existing = entry["suites"].get("top500")
                merged_map: dict[tuple[str, str], dict[str, Any]] = {}
                for src_block in ([existing, sdata] if existing else [sdata]):
                    for row in src_block.get("crates", []):
                        key = (row["name"], row["version"])
                        if key not in merged_map or merged_map[key].get("status") == "skipped_host":
                            merged_map[key] = row
                crates = sorted(merged_map.values(), key=lambda r: (r.get("rank") if r.get("rank") is not None else 10**9, r["name"]))
                shards = sorted(set(
                    ((existing.get("shards") or ([existing["shard"]] if existing and existing.get("shard") else [])) if existing else [])
                    + (sdata.get("shards") or ([sdata["shard"]] if sdata.get("shard") else []))
                ))
                entry["suites"]["top500"] = {
                    **({"shards": shards} if shards else {}),
                    "status": "ok" if ((existing and existing.get("status") == "ok") or sdata.get("status") == "ok") else sdata.get("status"),
                    "toolchain": (existing.get("toolchain") if existing else None) or sdata.get("toolchain"),
                    "top_n": max(int(existing.get("top_n") or 0) if existing else 0, int(sdata.get("top_n") or 0)) or len(crates),
                    "budget_exhausted": bool((existing and existing.get("budget_exhausted")) or sdata.get("budget_exhausted")),
                    "crates": crates,
                    "summary": aggregate_top500_results(crates),
                }
            elif sname == "shopify" and sname in entry["suites"]:
                existing = entry["suites"]["shopify"]
                merged_profs = {r["profile"]: r for src_b in (existing, sdata) for r in src_b.get("profiles", []) if isinstance(r, dict) and "profile" in r}
                prof_list = list(merged_profs.values())
                merged_st = (
                    "failed" if any(r.get("status") == "failed" for r in prof_list)
                    else ("output_mismatch" if any(r.get("status") == "output_mismatch" for r in prof_list)
                          else ("ok" if prof_list else (sdata.get("status") or existing.get("status") or "skipped")))
                )
                entry["suites"]["shopify"] = {**existing, **sdata, "status": merged_st, "profiles": prof_list}
            else:
                entry["suites"][sname] = sdata

    for rep in loaded:
        for side_k in ("baseline", "head"):
            if not refs.get(side_k) and (rep.get("refs") or {}).get(side_k):
                refs[side_k] = rep["refs"][side_k]
        rep_cfg = rep.get("config") or {}
        for c in rep_cfg.get("compare") or ():
            if c in ALL_COMPARE_COMPILERS and c not in merged_compare:
                merged_compare.append(c)
        _merge_tools(merged_cmp_tools, rep_cfg.get("comparison_tools"))
        _merge_tools(merged_prec_tools, rep_cfg.get("precision_tools"))
        for tgt, tblock in _report_target_blocks(rep).items():
            _merge_tools(merged_cmp_tools, tblock.get("comparison_tools"))
            _merge_tools(merged_prec_tools, tblock.get("precision_tools"))
            _ingest_target(tgt, tblock.get("host", {}), tblock.get("suites", {}), tblock.get("comparison_tools") or rep_cfg.get("comparison_tools"), tblock.get("precision_tools") or rep_cfg.get("precision_tools"))

    if merged_compare:
        config["compare"] = merged_compare
    if merged_cmp_tools:
        config["comparison_tools"] = merged_cmp_tools
    if merged_prec_tools:
        config["precision_tools"] = merged_prec_tools

    combined: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "merged_from": len(loaded), "refs": refs, "config": config, "targets": targets,
    }
    if len(targets) == 1:
        sole = next(iter(targets.values()))
        combined["host"], combined["suites"] = sole["host"], sole["suites"]

    eff_max_reg, _, eff_floor_s = _resolve_precision_thresholds(combined, max_regression_pct, max_ir_regression_pct=max_ir_regression_pct, abs_noise_floor_s=abs_noise_floor_s)
    for tblock in targets.values():
        tsuites = tblock.get("suites") or {}
        if isinstance(prog := tsuites.get("programs"), dict):
            for row in prog.get("programs", []):
                if ps := _compute_pair_stats(row.get("baseline"), row.get("head"), prefix="runtime_", max_regression_pct=eff_max_reg, abs_noise_floor_s=eff_floor_s):
                    row["runtime_stats"] = ps
        if isinstance(kern := tsuites.get("kernels"), dict):
            for row in kern.get("kernels", []):
                bs, hs = (row.get("baseline") or {}).get("samples_s"), (row.get("head") or {}).get("samples_s")
                if bs and hs and (kcmp := compare_timing_samples(bs, hs, max_regression_pct=eff_max_reg, abs_noise_floor_s=eff_floor_s)):
                    row["runtime_stats"] = {"wall": kcmp}
        for pname in CARGO_PROJECT_SUITES:
            if isinstance(sd := tsuites.get(pname), dict):
                if ps := _compute_pair_stats(sd.get("baseline"), sd.get("head"), prefix="runtime_", max_regression_pct=eff_max_reg, abs_noise_floor_s=eff_floor_s):
                    sd["runtime_stats"] = ps

    regs, noisy = analyze_report_findings(combined, max_regression_pct, max_ir_regression_pct=max_ir_regression_pct, abs_noise_floor_s=abs_noise_floor_s)
    combined["regressions"] = regs
    if noisy:
        combined["noisy_deltas"] = noisy
    return combined


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------


def _fmt_sec(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "-"
    return f"{v * 1000:.1f} ms" if v < 0.1 else f"{v:.{decimals}f} s"


def _fmt_ir_compact(v: int | None) -> str:
    if v is None:
        return "-"
    for div, suf, dec in ((1_000_000_000, "B", 2), (1_000_000, "M", 1), (1_000, "K", 1)):
        if v >= div:
            return f"{v / div:.{dec}f}{suf}"
    return str(v)


def _fmt_delta(head_v: float | int | None, base_v: float | int | None, threshold: float) -> str:
    d = pct_delta(head_v, base_v)
    return "-" if d is None else f"{d:+.1f}%{' :warning:' if d > threshold else ''}"


def _fmt_timing_delta(
    head_v: float | None,
    base_v: float | None,
    threshold: float,
    *,
    base_samples: list[float] | None = None,
    head_samples: list[float] | None = None,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> str:
    if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
        cmp = compare_timing_samples(base_samples, head_samples, max_regression_pct=threshold, abs_noise_floor_s=abs_noise_floor_s)
        if not cmp or cmp["delta_pct"] is None:
            return "-"
        d = cmp["delta_pct"]
        return f"{d:+.1f}% :warning:" if cmp["is_regression"] else (f"{d:+.1f}% (~)" if cmp["above_threshold"] else f"{d:+.1f}%")
    d = pct_delta(head_v, base_v)
    if d is None:
        return "-"
    if d > threshold:
        return f"{d:+.1f}% (~)" if (abs_noise_floor_s > 0.0 and float(head_v) - float(base_v) < abs_noise_floor_s) else f"{d:+.1f}% :warning:"
    return f"{d:+.1f}%"


def _is_timing_regression(
    base_v: float | None,
    head_v: float | None,
    threshold: float,
    *,
    base_samples: list[float] | None = None,
    head_samples: list[float] | None = None,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> bool:
    if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
        cmp = compare_timing_samples(base_samples, head_samples, max_regression_pct=threshold, abs_noise_floor_s=abs_noise_floor_s)
        return bool(cmp and cmp["is_regression"])
    d = pct_delta(head_v, base_v)
    return bool(d is not None and d > threshold and not (abs_noise_floor_s > 0.0 and float(head_v) - float(base_v) < abs_noise_floor_s))


def _fmt_wall_runtime_delta(
    b: dict[str, Any], h: dict[str, Any], threshold: float, *, abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0
) -> str:
    b_cpu, h_cpu = b.get("runtime_cpu_median_s"), h.get("runtime_cpu_median_s")
    if b_cpu is None or h_cpu is None or float(b_cpu) <= 0.0 or float(h_cpu) <= 0.0:
        return _fmt_timing_delta(
            h.get("runtime_median_s"), b.get("runtime_median_s"), threshold,
            base_samples=b.get("runtime_samples_s"), head_samples=h.get("runtime_samples_s"), abs_noise_floor_s=abs_noise_floor_s,
        )
    bw, hw = b.get("runtime_samples_s"), h.get("runtime_samples_s")
    if bw and hw and len(bw) >= 3 and len(hw) >= 3:
        cmp = compare_timing_samples(bw, hw, max_regression_pct=threshold, abs_noise_floor_s=abs_noise_floor_s)
        d = cmp["delta_pct"] if cmp else None
    else:
        d = pct_delta(h.get("runtime_median_s"), b.get("runtime_median_s"))
    if d is None:
        return "-"
    if d > threshold:
        cpu_reg = _is_timing_regression(
            b_cpu, h_cpu, threshold, base_samples=b.get("runtime_cpu_samples_s"),
            head_samples=h.get("runtime_cpu_samples_s"), abs_noise_floor_s=abs_noise_floor_s,
        )
        return f"{d:+.1f}% :warning:" if cpu_reg else f"{d:+.1f}% (~)"
    return f"{d:+.1f}%"


def _fmt_speedup(ref_v: float | None, val: float | None) -> str:
    return "-" if (ref_v is None or val is None or val <= 0) else f"{ref_v / val:.2f}x"


def _cap_markdown_bytes(md: str, max_bytes: int = MAX_MARKDOWN_BYTES) -> str:
    if len(md.encode("utf-8")) <= max_bytes:
        return md
    notice = (
        f"\n\n---\n_Report truncated at {max_bytes // 1024} KiB to stay within GitHub Actions step summary limits. "
        "Download the `benchmark-report` artifact (`combined.json`) for complete results._\n"
    )
    budget = max(0, max_bytes - len(notice.encode("utf-8")))
    if budget == 0:
        return notice.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    kept, used = [], 0
    for line in md.splitlines(keepends=True):
        b = len(line.encode("utf-8"))
        if used + b > budget:
            break
        kept.append(line)
        used += b
    result = "".join(kept).rstrip() + notice
    return result.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore") if len(result.encode("utf-8")) > max_bytes else result


def _fmt_md_status(side: dict[str, Any] | None) -> str:
    if not side:
        return "-"
    if side.get("whole_build_fallback"):
        return "**failed** (whole-build fallback)"
    st = str(side.get("status") or "unknown")
    return "ok" if st == "ok" else f"**{escape_md_cell(st)}**"


def _fmt_build_wall(side: dict[str, Any] | None, ok: bool) -> str:
    wall = (side or {}).get("cold_wall_s")
    if ok:
        return _fmt_sec(wall)
    if (side or {}).get("status") == "skipped":
        return "skipped"
    return f"failed ({_fmt_sec(wall)})" if wall is not None else "failed"


def _fmt_compare_prog_run(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "-"
    if entry.get("status") == "skipped":
        return "skipped"
    if not entry.get("compiled"):
        return "failed"
    if entry.get("runtime_error"):
        return "err"
    med = entry.get("runtime_median_s")
    return "-" if med is None else f"{_fmt_sec(med, 3)}{' (!)' if entry.get('output_matches_cargo') is False else ''}"


def _fmt_compare_prog_compile(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "-"
    return "skipped" if entry.get("status") == "skipped" else ("failed" if not entry.get("compiled") else _fmt_sec(entry.get("compile_wall_s")))


def _fmt_store_stats_cell(st: dict[str, Any] | None) -> str:
    if not isinstance(st, dict) or st.get("source") == "none":
        return "-"
    hits, misses = int(st.get("hits") or 0), int(st.get("misses") or 0)
    tot = hits + misses
    if tot == 0:
        return "-"
    rate = f"{float(st['hit_rate_pct']):.0f}%" if st.get("hit_rate_pct") is not None else "-"
    return (
        f"{hits}/{tot} ({rate}) [{int(st.get('hits_clone') or 0)} clone, "
        f"{int(st.get('hits_hardlink') or 0)} link, {int(st.get('hits_copy') or 0)} copy; "
        f"{format_bytes(int(st.get('hit_bytes_total') or 0))}]"
    )


def _fmt_disk_cell(sc: dict[str, Any] | None, key: str = "combined") -> str:
    d = ((sc or {}).get("disk") or {}).get(key)
    return f"{format_bytes(d.get('allocated_bytes'))} / {format_bytes(d.get('apparent_bytes'))}" if isinstance(d, dict) else "-"


def _fmt_scenario_bad_cell(sc: dict[str, Any] | None) -> str | None:
    if not sc:
        return "-"
    if sc.get("status") == "skipped":
        return "skipped"
    if not _side_build_ok(sc):
        if sc.get("whole_build_fallback"):
            return "**failed** (whole-build fallback)"
        tot_n = int(sc.get("runs_total") or 0)
        return f"**failed** ({int(sc.get('runs_ok') or 0)}/{tot_n} ok)" if tot_n > 1 else "**failed**"
    return None


def _fmt_compare_tools_line(tools: dict[str, Any] | None) -> str | None:
    if not isinstance(tools, dict) or not tools:
        return None
    parts: list[str] = []
    if isinstance(clif := tools.get("cranelift"), dict):
        detail = f"`{escape_md_cell(clif.get('component') or 'rustc-codegen-cranelift-preview', max_len=80)}`"
        if clif.get("version"):
            detail += f" (`{escape_md_cell(clif['version'], max_len=80)}`)"
        elif clif.get("toolchain"):
            detail += f" on `{escape_md_cell(clif['toolchain'], max_len=64)}`"
        if clif.get("available") is False:
            detail += " — unavailable"
        parts.append(f"Cranelift ({detail})")
    if isinstance(blz := tools.get("blaze"), dict):
        if blz.get("version"):
            detail = f"`{escape_md_cell(blz['version'], max_len=100)}`" + (f", {escape_md_cell(blz['mode'], max_len=32)}" if blz.get("mode") else "")
            if blz.get("available") is False:
                detail += " — unavailable"
        else:
            detail = "unavailable"
        parts.append(f"Blaze ({detail})")
    return ", ".join(parts) or None


def _fmt_precision_tools_line(cfg: dict[str, Any] | None, ir_threshold: float, noise_floor_s: float) -> str | None:
    if not isinstance(cfg, dict) or not isinstance(p_tools := cfg.get("precision_tools"), dict) or not p_tools:
        return None
    parts = ["interleaved A/B timing + `wait4` CPU time", f"noise floor `{noise_floor_s * 1000:.1f} ms`"]
    if isinstance(cg := p_tools.get("cachegrind"), dict):
        if cg.get("available"):
            parts.append(f"Cachegrind `Ir` (`{escape_md_cell(cg.get('version') or 'valgrind', max_len=64)}`, threshold `{ir_threshold:.1f}%`)")
        elif cg.get("reason"):
            parts.append(f"Cachegrind `Ir` unavailable ({escape_md_cell(cg['reason'], max_len=80)})")
    return ", ".join(parts)


def _render_md_table(lines: list[str], headers: list[str], aligns: list[str], rows: list[list[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(aligns) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def _render_suite_preamble(lines: list[str], title: str, sdata: dict[str, Any]) -> bool:
    """Append suite heading and handle skipped/error states; return True if body should render."""
    lines.extend([title, ""])
    if sdata.get("status") == "skipped":
        lines.extend([f"_Skipped: {escape_md_cell(sdata.get('reason', 'unavailable'))}_", ""])
        return False
    if sdata.get("status") == "error":
        lines.extend([f"_Error: {escape_md_cell(sdata.get('error', 'unexpected error'))}_", ""])
        return False
    return True


def _render_variant_notes(
    lines: list[str],
    sides: list[tuple[str, dict[str, Any], bool]],
    *,
    cmp_objs: list[tuple[str, str, dict[str, Any], bool]] = (),
    include_fallbacks: bool = False,
) -> None:
    notes: list[str] = []
    for s_label, s_obj, s_ok in sides:
        if not s_ok and s_obj.get("error"):
            notes.append(f"- **{s_label} failed:** {escape_md_cell(s_obj['error'])}")
        if include_fallbacks:
            by_sc = (s_obj.get("forge_fallback_warnings") or {}).get("by_scenario") or {}
            if by_sc:
                sc_list = ", ".join(f"{fmt_md_code(k)} ({v.get('count', 0)})" for k, v in by_sc.items())
                notes.append(f"- **{s_label} LLVM fallback warnings:** {sc_list}")
    for _, title, obj, ok in cmp_objs:
        if not ok and obj.get("error"):
            verb = "skipped" if obj.get("status") == "skipped" else "failed"
            notes.append(f"- **{title} (informational) {verb}:** {escape_md_cell(obj['error'])}")
        elif ok and obj.get("runtime_error"):
            notes.append(f"- **{title} (informational) runtime error:** {escape_md_cell(obj['runtime_error'])}")
    if notes:
        lines.extend(notes)
        lines.append("")


def _render_programs_md(
    lines: list[str], prog: dict[str, Any], base_label: str, head_label: str, max_reg: float, ir_threshold: float, noise_floor_s: float
) -> None:
    if not _render_suite_preamble(lines, "### Programs (`bench/programs/*.rs`)", prog):
        return
    prog_rows = prog.get("programs", [])
    cmp_cols = [c for c in ALL_COMPARE_COMPILERS if any(c in r for r in prog_rows)]
    has_cpu = any((r.get(k) or {}).get("runtime_cpu_median_s") is not None for r in prog_rows for k in ("cargo", "baseline", "head"))
    has_ir = any((r.get(k) or {}).get("cachegrind_ir") is not None for r in prog_rows for k in ("cargo", "baseline", "head"))
    cmp_titles = {"cranelift": "Cranelift", "blaze": "Blaze"}
    cmp_short = {"cranelift": "clif", "blaze": "blaze"}
    short_list = " / ".join(["`cargo`", *(f"`{cmp_short[c]}`" for c in cmp_cols), f"`{base_label}`", f"`{head_label}`"])
    headers = [
        "Program", "Status", "Cargo run", *(f"{cmp_titles[c]} run" for c in cmp_cols),
        f"`{base_label}` run", f"`{head_label}` run", f"Δ vs `{base_label}`",
        f"Compile ({short_list})", f"Size ({short_list})",
        *([] if not has_cpu else [f"CPU (`{base_label}` / `{head_label}` / Δ)"]),
        *([] if not has_ir else [f"`Ir` (`cargo` / `{base_label}` / `{head_label}` / Δ)"]),
    ]
    aligns = ["---", "---", "---:", *("---:" for _ in cmp_cols), "---:", "---:", "---:", "---:", "---:", *(["---:"] if has_cpu else []), *(["---:"] if has_ir else [])]
    table_rows: list[list[str]] = []
    for r in prog_rows:
        c, b, h = r["cargo"], r["baseline"], r["head"]
        b_ok, h_ok = bool(b.get("compiled")), bool(h.get("compiled"))
        rt_ok = b_ok and h_ok and b.get("runtime_error") is None and h.get("runtime_error") is None
        comp_parts = [_fmt_sec(c.get("compile_wall_s")), *(_fmt_compare_prog_compile(r.get(col)) for col in cmp_cols), _fmt_sec(b.get("compile_wall_s")), _fmt_sec(h.get("compile_wall_s"))]
        size_parts = [format_bytes(c.get("binary_size_bytes")), *(format_bytes((r.get(col) or {}).get("binary_size_bytes")) for col in cmp_cols), format_bytes(b.get("binary_size_bytes")), format_bytes(h.get("binary_size_bytes"))]
        row_cells = [
            fmt_md_code(r.get("name")), escape_md_cell(r.get("status")), _fmt_sec(c.get("runtime_median_s"), 3),
            *(_fmt_compare_prog_run(r.get(col)) for col in cmp_cols),
            _fmt_sec(b.get("runtime_median_s"), 3), _fmt_sec(h.get("runtime_median_s"), 3),
            _fmt_wall_runtime_delta(b, h, max_reg, abs_noise_floor_s=noise_floor_s) if rt_ok else "-",
            " / ".join(comp_parts), " / ".join(size_parts),
        ]
        if has_cpu:
            cpu_d = _fmt_timing_delta(h.get("runtime_cpu_median_s"), b.get("runtime_cpu_median_s"), max_reg, base_samples=b.get("runtime_cpu_samples_s"), head_samples=h.get("runtime_cpu_samples_s"), abs_noise_floor_s=noise_floor_s) if rt_ok else "-"
            row_cells.append(f"{_fmt_sec(b.get('runtime_cpu_median_s'), 3)} / {_fmt_sec(h.get('runtime_cpu_median_s'), 3)} / {cpu_d}")
        if has_ir:
            ir_d = _fmt_delta(h.get("cachegrind_ir"), b.get("cachegrind_ir"), ir_threshold) if (b_ok and h_ok) else "-"
            row_cells.append(f"{_fmt_ir_compact(c.get('cachegrind_ir'))} / {_fmt_ir_compact(b.get('cachegrind_ir'))} / {_fmt_ir_compact(h.get('cachegrind_ir'))} / {ir_d}")
        table_rows.append(row_cells)
    _render_md_table(lines, headers, aligns, table_rows)


def _render_kernels_md(
    lines: list[str], kernels: dict[str, Any], base_label: str, head_label: str, max_reg: float, noise_floor_s: float
) -> None:
    if not _render_suite_preamble(lines, "### Kernels (`bench/kernels`, 20 O3 crypto/hash/SIMD/inflate/auto-vec)", kernels):
        return
    krows, kbuild = kernels.get("kernels", []), kernels.get("build") or {}
    cb, bb, hb = kbuild.get("cargo") or {}, kbuild.get("baseline") or {}, kbuild.get("head") or {}
    c_ok, b_ok, h_ok = (_side_build_ok(cb), _side_build_ok(bb), _side_build_ok(hb)) if kbuild else (True, True, True)
    bh_ok = b_ok and h_ok
    fmt_ms = lambda v: "-" if v is None else f"{v * 1000.0:.2f} ms"
    fmt_rat = lambda v: "-" if v is None else f"{v:.4f}x"

    k_count = int(kernels.get("kernel_count") or len(krows))
    ck_ok_cnt = int(kernels["checksum_identical_count"]) if kernels.get("checksum_identical_count") is not None else sum(1 for r in krows if r.get("checksum_identical"))
    geo_hc, geo_bc, geo_hb = kernels.get("geomean_head_over_cargo"), kernels.get("geomean_baseline_over_cargo"), kernels.get("geomean_head_over_baseline")
    lt1_h = kernels["lt_1x_llvm_head"] if kernels.get("lt_1x_llvm_head") is not None else sum(1 for r in krows if r.get("head_over_cargo") is not None and r["head_over_cargo"] < 1.0)
    lt1_b = kernels["lt_1x_llvm_baseline"] if kernels.get("lt_1x_llvm_baseline") is not None else sum(1 for r in krows if r.get("baseline_over_cargo") is not None and r["baseline_over_cargo"] < 1.0)
    ck_summary = f"{ck_ok_cnt}/{k_count} identical" if (ck_ok_cnt == k_count and k_count > 0) else f"**{ck_ok_cnt}/{k_count} MISMATCH**"
    fb_b, fb_h = int(bb.get("fallbacks", 0)), int(hb.get("fallbacks", 0))
    fb_summary = f"`{base_label}`={fb_b}, `{head_label}`={fb_h if fb_h == 0 else f'**{fb_h}**'}"
    lines.append(
        f"- **Toolchain:** {fmt_md_code(kernels.get('toolchain') or '')} | **Rounds:** `{kernels.get('runs') or '-'}` | "
        f"**Geomean vs LLVM:** `{head_label}`={fmt_rat(geo_hc)}, `{base_label}`={fmt_rat(geo_bc)} | "
        f"**Geomean `{head_label}`/`{base_label}`:** {fmt_rat(geo_hb)} | "
        f"**`< 1.000x` LLVM:** `{head_label}` {lt1_h}/{k_count}, `{base_label}` {lt1_b}/{k_count} | "
        f"**Checksums:** {ck_summary} | **LLVM fallbacks:** {fb_summary}"
    )
    if kbuild:
        lines.append(
            f"- **Build:** compile `{_fmt_sec(cb.get('compile_wall_s'))}` / `{_fmt_sec(bb.get('compile_wall_s'))}` / `{_fmt_sec(hb.get('compile_wall_s'))}` | "
            f"size `{format_bytes(cb.get('binary_size_bytes'))}` / `{format_bytes(bb.get('binary_size_bytes'))}` / `{format_bytes(hb.get('binary_size_bytes'))}` "
            f"(stripped `{format_bytes(cb.get('stripped_size_bytes'))}` / `{format_bytes(bb.get('stripped_size_bytes'))}` / `{format_bytes(hb.get('stripped_size_bytes'))}`)"
        )
    lines.append("")
    rows: list[list[str]] = []
    for kr in krows:
        ck_v, bk_v, hk_v = kr.get("cargo") or {}, kr.get("baseline") or {}, kr.get("head") or {}
        rt_ok = bh_ok and bk_v.get("error") is None and hk_v.get("error") is None
        k_delta = _fmt_timing_delta(hk_v.get("median_s"), bk_v.get("median_s"), max_reg, base_samples=bk_v.get("samples_s"), head_samples=hk_v.get("samples_s"), abs_noise_floor_s=noise_floor_s) if rt_ok else "-"
        ck_cell = f"`{escape_md_cell(kr.get('checksum') or 'ok', max_len=24)}`" if kr.get("checksum_identical") else ("**err**" if (hk_v.get("error") or ck_v.get("error") or bk_v.get("error")) else "**MISMATCH**")
        rows.append([fmt_md_code(kr.get("name")), fmt_ms(ck_v.get("median_s")), fmt_ms(bk_v.get("median_s")), fmt_ms(hk_v.get("median_s")), fmt_rat(kr.get("head_over_cargo")), fmt_rat(kr.get("baseline_over_cargo")), k_delta, ck_cell])
    rows.append([f"**Geomean** (`< 1.000x` LLVM: {lt1_h}/{k_count} vs {lt1_b}/{k_count})", "-", "-", "-", f"**{fmt_rat(geo_hc)}**", f"**{fmt_rat(geo_bc)}**", f"**{f'{(geo_hb - 1.0) * 100.0:+.2f}%' if geo_hb is not None else '-'}**", ck_summary])
    _render_md_table(
        lines,
        ["Kernel", "`cargo` (LLVM)", f"`forge {base_label}`", f"`forge {head_label}`", f"`{head_label}` / LLVM", f"`{base_label}` / LLVM", f"Δ `{head_label}` vs `{base_label}`", "Checksum"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
        rows,
    )
    if kbuild and not (c_ok and b_ok and h_ok):
        _render_variant_notes(lines, [("`cargo`", cb, c_ok), (f"`forge {base_label}`", bb, b_ok), (f"`forge {head_label}`", hb, h_ok)])


def _render_cargo_project_md(
    lines: list[str], pname: str, sd: dict[str, Any], base_label: str, head_label: str, max_reg: float, ir_threshold: float, noise_floor_s: float
) -> None:
    if not _render_suite_preamble(lines, f"### `{pname}` ({fmt_md_code(sd.get('toolchain', ''))})", sd):
        return
    c, b, h = sd["cargo"], sd["baseline"], sd["head"]
    c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
    ch_ok, bh_ok = c_ok and h_ok, b_ok and h_ok
    cmp_titles = {"cranelift": "Cranelift", "blaze": "Blaze"}
    cmp_objs = [(col, cmp_titles[col], sd[col], _side_build_ok(sd[col])) for col in ALL_COMPARE_COMPILERS if col in sd]
    all_objs = [c, *(obj for _, _, obj, _ in cmp_objs), b, h]
    all_ok = c_ok and b_ok and h_ok and all(ok for _, _, _, ok in cmp_objs)

    rows: list[list[str]] = []
    if not all_ok:
        rows.append(["Status", _fmt_md_status(c), *(_fmt_md_status(obj) for _, _, obj, _ in cmp_objs), _fmt_md_status(b), _fmt_md_status(h), "-", "-"])
    rows.append(["Cold build (wall)", _fmt_build_wall(c, c_ok), *(_fmt_build_wall(obj, ok) for _, _, obj, ok in cmp_objs), _fmt_build_wall(b, b_ok), _fmt_build_wall(h, h_ok), _fmt_speedup(c.get("cold_wall_s"), h.get("cold_wall_s")) if ch_ok else "-", _fmt_timing_delta(h.get("cold_wall_s"), b.get("cold_wall_s"), max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else "-"])
    for label, key in (("Warm rebuild (wall)", "warm_wall_s"), ("No-op rebuild (wall)", "noop_wall_s")):
        rows.append([label, _fmt_sec(c.get(key)), *(_fmt_sec(obj.get(key)) for _, _, obj, _ in cmp_objs), _fmt_sec(b.get(key)), _fmt_sec(h.get(key)), _fmt_speedup(c.get(key), h.get(key)) if ch_ok else "-", _fmt_timing_delta(h.get(key), b.get(key), max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else "-"])
    for label, key, required in (("Binary size", "binary_size_bytes", True), ("Stripped size", "stripped_size_bytes", False)):
        if required or any(x.get(key) is not None for x in all_objs):
            rows.append([label, format_bytes(c.get(key)), *(format_bytes(obj.get(key)) for _, _, obj, _ in cmp_objs), format_bytes(b.get(key)), format_bytes(h.get(key)), _fmt_delta(h.get(key), c.get(key), 9999) if ch_ok else "-", _fmt_delta(h.get(key), b.get(key), max_reg) if bh_ok else "-"])
    if any(x.get("runtime_median_s") is not None for x in all_objs):
        rows.append(["Runtime (median)", _fmt_sec(c.get("runtime_median_s"), 3), *("err" if obj.get("runtime_error") else _fmt_sec(obj.get("runtime_median_s"), 3) for _, _, obj, _ in cmp_objs), _fmt_sec(b.get("runtime_median_s"), 3), _fmt_sec(h.get("runtime_median_s"), 3), _fmt_speedup(c.get("runtime_median_s"), h.get("runtime_median_s")) if ch_ok else "-", _fmt_wall_runtime_delta(b, h, max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else "-"])
    if any(x.get("runtime_cpu_median_s") is not None for x in all_objs):
        rows.append(["Runtime CPU (median)", _fmt_sec(c.get("runtime_cpu_median_s"), 3), *("err" if obj.get("runtime_error") else _fmt_sec(obj.get("runtime_cpu_median_s"), 3) for _, _, obj, _ in cmp_objs), _fmt_sec(b.get("runtime_cpu_median_s"), 3), _fmt_sec(h.get("runtime_cpu_median_s"), 3), _fmt_speedup(c.get("runtime_cpu_median_s"), h.get("runtime_cpu_median_s")) if ch_ok else "-", _fmt_timing_delta(h.get("runtime_cpu_median_s"), b.get("runtime_cpu_median_s"), max_reg, base_samples=b.get("runtime_cpu_samples_s"), head_samples=h.get("runtime_cpu_samples_s"), abs_noise_floor_s=noise_floor_s) if bh_ok else "-"])
    if any(x.get("cachegrind_ir") is not None for x in (c, b, h)):
        fmt_ir = lambda x: f"{x['cachegrind_ir']:,}" if x.get("cachegrind_ir") is not None else "-"
        rows.append(["Instructions (`Ir`)", fmt_ir(c), *("-" for _ in cmp_objs), fmt_ir(b), fmt_ir(h), _fmt_delta(h.get("cachegrind_ir"), c.get("cachegrind_ir"), 9999) if ch_ok else "-", _fmt_delta(h.get("cachegrind_ir"), b.get("cachegrind_ir"), ir_threshold) if bh_ok else "-"])
    rows.append(["LLVM fallbacks", "0", *("-" for _ in cmp_objs), str(b.get("fallbacks", 0)), str(h.get("fallbacks", 0)), "-", f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"])
    if sd.get("identical_stdout") is not None:
        fmt_out = lambda obj, ok: "-" if not ok else ("err" if obj.get("runtime_error") else ("yes" if obj.get("output_matches_cargo") is True else ("**NO**" if obj.get("output_matches_cargo") is False else "-")))
        rows.append(["Identical stdout", "-", *(fmt_out(obj, ok) for _, _, obj, ok in cmp_objs), "-", "yes" if sd["identical_stdout"] else "**NO**", "-", "-"])

    _render_md_table(
        lines,
        ["Metric", "`cargo` (LLVM)", *(title for _, title, _, _ in cmp_objs), f"`forge {base_label}`", f"`forge {head_label}`", "Head vs Cargo", f"Δ Head vs `{base_label}`"],
        ["---", "---:", *("---:" for _ in cmp_objs), "---:", "---:", "---:", "---:"],
        rows,
    )
    if not all_ok or any(obj.get("runtime_error") for _, _, obj, _ in cmp_objs):
        _render_variant_notes(lines, [("`cargo`", c, c_ok), (f"`forge {base_label}`", b, b_ok), (f"`forge {head_label}`", h, h_ok)], cmp_objs=cmp_objs)


def _render_shopify_md(
    lines: list[str], shopify: dict[str, Any], base_label: str, head_label: str, max_reg: float, ir_threshold: float
) -> None:
    if not _render_suite_preamble(lines, "### Shopify Function (wasm32-wasip1)", shopify):
        return
    size_lim, instr_lim = SHOPIFY_SIZE_LIMIT, SHOPIFY_INSTR_LIMIT
    lines.extend([
        f"- **Toolchain:** {fmt_md_code(shopify.get('toolchain') or '')} | **Runner:** `{escape_md_cell(shopify.get('runner') or 'unknown', max_len=64)}` | "
        f"**Limits:** {size_lim // 1024} KB `.wasm`, {instr_lim:,} executed instructions (`(!)` = over, hard-fail) | **Deterministic gate:** `{ir_threshold:.1f}%`",
        "",
    ])
    fmt_kb = lambda v: "-" if v is None else f"{v / 1024:.1f} KB"
    fmt_ex = lambda v: "-" if v is None else f"{v:,}{' (!)' if v > instr_lim else ''}"
    rows: list[list[str]] = []
    notes: list[str] = []
    for prow in shopify.get("profiles", []):
        prof = prow.get("profile", "")
        c, b, h = prow.get("cargo") or {}, prow.get("baseline") or {}, prow.get("head") or {}
        c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
        bh_ok = b_ok and h_ok
        for v_key, v_label, v_obj, v_ok in (("cargo", "`cargo` (LLVM)", c, c_ok), ("baseline", f"`forge {base_label}`", b, b_ok), ("head", f"`forge {head_label}`", h, h_ok)):
            sz = v_obj.get("wasm_size_bytes")
            size_cell = f"{fmt_kb(sz)} ({100.0 * sz / size_lim:.0f}%){' (!)' if sz > size_lim else ''}" if sz is not None else "-"
            gz = v_obj.get("gzip_size_bytes") if v_obj.get("gzip_size_bytes") is not None else v_obj.get("gzip_bytes")
            cb, si, loc = v_obj.get("code_bytes"), v_obj.get("static_instrs"), v_obj.get("locals")
            code_cell = f"{fmt_kb(cb)} / {f'{si:,}' if si is not None else '-'} / {f'{loc:,}' if loc is not None else '-'}" if any(x is not None for x in (cb, si, loc)) else "-"
            e3, e50, e200 = v_obj.get("exec_3"), v_obj.get("exec_50"), v_obj.get("exec_200")
            exec_cell = f"{fmt_ex(e3)} / {fmt_ex(e50)} / {fmt_ex(e200)}" if any(x is not None for x in (e3, e50, e200)) else "-"
            build_cell = f"{_fmt_sec(v_obj.get('clean_wall_s'))} / {_fmt_sec(v_obj.get('incr_wall_s'))}" if v_ok else (f"failed ({_fmt_sec(v_obj['clean_wall_s'])})" if v_obj.get("clean_wall_s") is not None else "failed")
            json_cell = _fmt_md_status(v_obj) if not v_ok else ("yes" if (v_key == "cargo" or v_obj.get("output_matches_cargo") is True) else ("**NO**" if v_obj.get("output_matches_cargo") is False else "-"))
            delta_cell = " / ".join([
                _fmt_delta(h.get("wasm_size_bytes"), b.get("wasm_size_bytes"), ir_threshold),
                _fmt_delta(h.get("static_instrs"), b.get("static_instrs"), ir_threshold),
                _fmt_delta(h.get("exec_3"), b.get("exec_3"), ir_threshold),
                _fmt_delta(h.get("exec_50"), b.get("exec_50"), ir_threshold),
                _fmt_delta(h.get("exec_200"), b.get("exec_200"), ir_threshold),
                _fmt_delta(h.get("clean_wall_s"), b.get("clean_wall_s"), max_reg),
                _fmt_delta(h.get("incr_wall_s"), b.get("incr_wall_s"), max_reg),
            ]) if (v_key == "head" and bh_ok) else "-"
            rows.append([fmt_md_code(prof), v_label, size_cell, fmt_kb(gz), code_cell, exec_cell, build_cell, json_cell, "0" if v_key == "cargo" else str(v_obj.get("fallbacks", 0)), delta_cell])
            if not v_ok and v_obj.get("error"):
                notes.append(f"- **{fmt_md_code(prof)} / {v_label} failed:** {escape_md_cell(v_obj['error'])}")
        for mm in prow.get("json_mismatches", []):
            if isinstance(mm, dict):
                notes.append(f"- **{fmt_md_code(prof)} JSON mismatch ({escape_md_cell(mm.get('variant'))}, {escape_md_cell(mm.get('cart_lines'))}L):** {escape_md_cell(mm.get('detail') or '')}")
    _render_md_table(
        lines,
        ["Profile", "Variant", f"Size (% of {size_lim // 1024} KB)", "gzip -9", "Code / Static Instrs / Locals", "Exec 3L / 50L / 200L", "Clean / Incr", "JSON", "Fallbacks", f"Δ `{head_label}` vs `{base_label}` (Size / Static / Exec 3L / 50L / 200L / Clean / Incr)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---", "---:", "---:"],
        rows,
    )
    if notes:
        lines.extend(notes)
        lines.append("")


def _render_poquelin_md(
    lines: list[str], poq: dict[str, Any], base_label: str, head_label: str, max_reg: float, noise_floor_s: float
) -> None:
    title = f"### `poquelin` ({fmt_md_code(poq.get('toolchain') or '')}, {fmt_md_code(str(poq.get('ref') or '')[:10])})"
    if not _render_suite_preamble(lines, title, poq):
        return
    c, b, h = poq["cargo"], poq["baseline"], poq["head"]
    c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
    bh_ok = b_ok and h_ok
    c_scs, b_scs, h_scs = c.get("scenarios") or {}, b.get("scenarios") or {}, h.get("scenarios") or {}
    fmt_sc = lambda sc: _fmt_scenario_bad_cell(sc) or f"{_fmt_sec(sc.get('wall_median_s'))} / {_fmt_sec(sc.get('cpu_median_s'))}"
    rows: list[list[str]] = []
    if not (c_ok and b_ok and h_ok):
        rows.append(["Status", _fmt_md_status(c), _fmt_md_status(b), _fmt_md_status(h), "-", "-"])
    for sc_name in POQUELIN_SCENARIOS:
        c_sc, b_sc, h_sc = c_scs.get(sc_name) or {}, b_scs.get(sc_name) or {}, h_scs.get(sc_name) or {}
        if not (c_sc or b_sc or h_sc):
            continue
        runs_n = max(int(c_sc.get("runs_total") or 0), int(b_sc.get("runs_total") or 0), int(h_sc.get("runs_total") or 0))
        rows.append([
            f"`{sc_name}` ({runs_n}x med)" if runs_n > 1 else f"`{sc_name}`",
            fmt_sc(c_sc), fmt_sc(b_sc), fmt_sc(h_sc),
            _fmt_speedup(c_sc.get("wall_median_s"), h_sc.get("wall_median_s")) if (_side_build_ok(c_sc) and _side_build_ok(h_sc)) else "-",
            _fmt_timing_delta(h_sc.get("wall_median_s"), b_sc.get("wall_median_s"), max_reg, base_samples=b_sc.get("wall_samples_s"), head_samples=h_sc.get("wall_samples_s"), abs_noise_floor_s=noise_floor_s) if (_side_build_ok(b_sc) and _side_build_ok(h_sc)) else "-",
        ])
    if any(x.get("first_vs_second_edit_ratio") is not None for x in (c, b, h)):
        fmt_r = lambda v: f"{float(v):.2f}x" if v is not None else "-"
        rows.append(["1st / 2nd edit ratio (after worktree)", fmt_r(c.get("first_vs_second_edit_ratio")), fmt_r(b.get("first_vs_second_edit_ratio")), fmt_r(h.get("first_vs_second_edit_ratio")), "-", "-"])
    c_rel_ok, b_rel_ok, h_rel_ok = _side_build_ok(c_scs.get("release")), _side_build_ok(b_scs.get("release")), _side_build_ok(h_scs.get("release"))
    for bin_name in POQUELIN_RELEASE_BINARIES:
        infos = [((s.get("release_binaries") or {}).get(bin_name) or {}) for s in (c, b, h)]
        fmt_b = lambda info: "-" if (info.get("binary_size_bytes") is None and info.get("stripped_size_bytes") is None) else f"{format_bytes(info.get('binary_size_bytes'))} / {format_bytes(info.get('stripped_size_bytes'))}"
        rows.append([f"`{bin_name}` size (raw / stripped)", *(fmt_b(i) for i in infos), _fmt_delta(infos[2].get("binary_size_bytes"), infos[0].get("binary_size_bytes"), 9999) if (c_rel_ok and h_rel_ok) else "-", _fmt_delta(infos[2].get("binary_size_bytes"), infos[1].get("binary_size_bytes"), max_reg) if (b_rel_ok and h_rel_ok) else "-"])
    c_sc2, b_sc2, h_sc2 = c_scs.get("second-checkout"), b_scs.get("second-checkout"), h_scs.get("second-checkout")
    if any((x or {}).get("disk") for x in (c_sc2, b_sc2, h_sc2)):
        for dkey, dlabel in (("checkout2_target", "2nd checkout disk (alloc / apparent)"), ("combined", "Combined disk c1+c2+store (alloc / app)")):
            allocs = [(((x or {}).get("disk") or {}).get(dkey) or {}).get("allocated_bytes") for x in (c_sc2, b_sc2, h_sc2)]
            rows.append([dlabel, _fmt_disk_cell(c_sc2, dkey), _fmt_disk_cell(b_sc2, dkey), _fmt_disk_cell(h_sc2, dkey), _fmt_delta(allocs[2], allocs[0], 9999), _fmt_delta(allocs[2], allocs[1], 9999)])
    if any((x or {}).get("store_stats") for x in (b_sc2, h_sc2)):
        rows.append(["2nd checkout store (hits, clone/link/copy)", "-", _fmt_store_stats_cell((b_sc2 or {}).get("store_stats")), _fmt_store_stats_cell((h_sc2 or {}).get("store_stats")), "-", "-"])
    rows.append(["LLVM fallbacks (all scenarios)", "0", str(b.get("fallbacks", 0)), str(h.get("fallbacks", 0)), "-", f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"])
    _render_md_table(lines, ["Scenario / Metric", "`cargo` (LLVM) (wall / CPU)", f"`forge {base_label}` (wall / CPU)", f"`forge {head_label}` (wall / CPU)", "Head vs Cargo", f"Δ Head vs `{base_label}`"], ["---", "---:", "---:", "---:", "---:", "---:"], rows)
    lines.extend(["_Disk `alloc` uses `st_blocks * 512` (hardlinks deduplicated; copy-on-write reflinks are counted once per file)._", ""])
    _render_variant_notes(lines, [("`cargo`", c, c_ok), (f"`forge {base_label}`", b, b_ok), (f"`forge {head_label}`", h, h_ok)], include_fallbacks=True)


def _render_worktree_stress_md(
    lines: list[str], wts: dict[str, Any], base_label: str, head_label: str, max_reg: float, noise_floor_s: float
) -> None:
    wts_n = int((wts.get("config") or {}).get("worktree_count") or DEFAULT_WORKTREE_STRESS_COUNT)
    title = f"### `worktree-stress` ({fmt_md_code(wts.get('toolchain') or '')}, {fmt_md_code(wts.get('fixture') or 'builtin-3crate')}, {wts_n} worktrees)"
    if not _render_suite_preamble(lines, title, wts):
        return
    c, b, h = wts["cargo"], wts["baseline"], wts["head"]
    c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
    bh_ok = b_ok and h_ok
    c_scs, b_scs, h_scs = c.get("scenarios") or {}, b.get("scenarios") or {}, h.get("scenarios") or {}
    sc_wall = lambda sc: sc.get("wall_s") if sc.get("wall_s") is not None else sc.get("wall_median_s")
    fmt_sc = lambda sc: _fmt_scenario_bad_cell(sc) or f"{_fmt_sec(sc_wall(sc))} / {format_bytes(sc.get('peak_rss_bytes'))} / {int(sc.get('peak_concurrent_rustc') or 0)}"
    rows: list[list[str]] = []
    if not (c_ok and b_ok and h_ok):
        rows.append(["Status", _fmt_md_status(c), _fmt_md_status(b), _fmt_md_status(h), "-", "-"])
    for sc_name in WORKTREE_STRESS_SCENARIOS:
        c_sc, b_sc, h_sc = c_scs.get(sc_name) or {}, b_scs.get(sc_name) or {}, h_scs.get(sc_name) or {}
        if not (c_sc or b_sc or h_sc):
            continue
        row_label = {"edit-first-after-worktree": "`edit-first-after-worktree` (run 1)", "edit-second-after-worktree": "`edit-second-after-worktree` (run 2)"}.get(sc_name, f"`{sc_name}`")
        rows.append([
            row_label, fmt_sc(c_sc), fmt_sc(b_sc), fmt_sc(h_sc),
            _fmt_speedup(sc_wall(c_sc), sc_wall(h_sc)) if (_side_build_ok(c_sc) and _side_build_ok(h_sc)) else "-",
            _fmt_timing_delta(sc_wall(h_sc), sc_wall(b_sc), max_reg, abs_noise_floor_s=noise_floor_s) if (_side_build_ok(b_sc) and _side_build_ok(h_sc)) else "-",
        ])
    if any(x.get("first_vs_second_edit_ratio") is not None for x in (c, b, h)):
        fmt_r = lambda v: f"{float(v):.2f}x" if v is not None else "-"
        rows.append(["1st / 2nd edit ratio (after worktree)", fmt_r(c.get("first_vs_second_edit_ratio")), fmt_r(b.get("first_vs_second_edit_ratio")), fmt_r(h.get("first_vs_second_edit_ratio")), "-", "-"])
    for disk_sc, disk_label in (("parallel-4wt-cold", f"{wts_n}-wt cold combined disk (alloc / app)"), ("parallel-4wt-divergent-edits", f"{wts_n}-wt divergent combined disk (alloc / app)"), ("second-checkout", "Fresh worktree+store disk (alloc / app)")):
        dss = [scs.get(disk_sc) for scs in (c_scs, b_scs, h_scs)]
        if any((x or {}).get("disk") for x in dss):
            allocs = [(((x or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes") for x in dss]
            rows.append([disk_label, *(_fmt_disk_cell(x) for x in dss), _fmt_delta(allocs[2], allocs[0], 9999), _fmt_delta(allocs[2], allocs[1], 9999)])
    rows.append(["LLVM fallbacks (all scenarios)", "0", str(b.get("fallbacks", 0)), str(h.get("fallbacks", 0)), "-", f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"])
    _render_md_table(lines, ["Scenario / Metric", "`cargo` (wall / RSS / rustc)", f"`forge {base_label}` (wall / RSS / rustc)", f"`forge {head_label}` (wall / RSS / rustc)", "Head vs Cargo", f"Δ Head vs `{base_label}`"], ["---", "---:", "---:", "---:", "---:", "---:"], rows)

    store_rows = [
        [f"`{sc_name}`", _fmt_store_stats_cell((b_scs.get(sc_name) or {}).get("store_stats")), _fmt_store_stats_cell((h_scs.get(sc_name) or {}).get("store_stats"))]
        for sc_name in WORKTREE_STRESS_SCENARIOS
        if _fmt_store_stats_cell((b_scs.get(sc_name) or {}).get("store_stats")) != "-" or _fmt_store_stats_cell((h_scs.get(sc_name) or {}).get("store_stats")) != "-"
    ]
    if store_rows:
        lines.extend(["#### Store Restore Breakdown (`FORGE_VERBOSE=1`)", ""])
        _render_md_table(lines, ["Scenario", f"`forge {base_label}` (hits/total, clone/link/copy)", f"`forge {head_label}` (hits/total, clone/link/copy)"], ["---", "---", "---"], store_rows)
    lines.extend(["_Peak RSS & concurrent `rustc` sampled across all worker process trees; disk `alloc` uses `st_blocks * 512` (hardlinks deduplicated by `(st_dev, st_ino)`)._", ""])
    _render_variant_notes(lines, [("`cargo`", c, c_ok), (f"`forge {base_label}`", b, b_ok), (f"`forge {head_label}`", h, h_ok)], include_fallbacks=True)


def _render_top500_md(lines: list[str], top: dict[str, Any], base_label: str, head_label: str) -> None:
    if not _render_suite_preamble(lines, "### Top Crates (`top500`)", top):
        return
    if top.get("budget_exhausted"):
        lines.extend(["_Note: One or more shards reached their soft time budget; partial results are included below._", ""])
    s = top.get("summary") or aggregate_top500_results(top.get("crates", []))
    bs, hs = s["baseline"], s["head"]
    tested_str = f"{s['total_tested']} ({s['host_compatible']} / {s['skipped_host']})"
    agg_cargo = f"{s['aggregate_speedup_vs_cargo']:.2f}x" if s.get("aggregate_speedup_vs_cargo") else "-"
    agg_base = f"{s['aggregate_speedup_vs_baseline']:.2f}x" if s.get("aggregate_speedup_vs_baseline") else "-"
    med_base = f"{s['median_speedup_vs_baseline']:.2f}x" if s.get("median_speedup_vs_baseline") else "-"
    _render_md_table(
        lines,
        ["Metric", f"`forge {base_label}`", f"`forge {head_label}`"],
        ["---", "---:", "---:"],
        [
            ["Crates tested (host-compatible / skipped)", tested_str, tested_str],
            ["Pass rate", f"{bs['passed']}/{s['host_compatible']} ({bs['pass_rate_pct']:.2f}%)", f"{hs['passed']}/{s['host_compatible']} ({hs['pass_rate_pct']:.2f}%)"],
            ["Zero-fallback passes", str(bs["zero_fallback_passed"]), str(hs["zero_fallback_passed"])],
            ["Total LLVM fallbacks", str(bs["total_fallbacks"]), str(hs["total_fallbacks"])],
            ["Aggregate speedup vs `cargo`", _fmt_speedup(s.get("cargo_total_wall_s"), s.get("baseline_total_wall_s")), agg_cargo],
            [f"Aggregate / median speedup (`{head_label}` vs `{base_label}`)", "-", f"{agg_base} / {med_base}"],
        ],
    )
    if s.get("regressed"):
        lines.extend([f"#### :warning: Regressed Crates ({len(s['regressed'])})", ""])
        _render_md_table(
            lines, ["Rank", "Crate", "Version", "Kind", "Detail"], ["---:", "---", "---", "---", "---"],
            [[escape_md_cell(r.get("rank") or "-"), fmt_md_code(r.get("name")), fmt_md_code(r.get("version")), fmt_md_code(r.get("kind")), escape_md_cell(r.get("error") or "")] for r in s["regressed"]],
        )
    if s.get("newly_fixed"):
        lines.extend([f"**Newly fixed builds ({len(s['newly_fixed'])}):** " + ", ".join(fmt_md_code(f"{x['name']}@{x['version']}") for x in s["newly_fixed"][:30]), ""])
    if s.get("fallback_fixed"):
        lines.extend([f"**Fallbacks eliminated ({len(s['fallback_fixed'])}):** " + ", ".join(f"{fmt_md_code(x['name'])} ({x['baseline_fallbacks']}->{x['head_fallbacks']})" for x in s["fallback_fixed"][:30]), ""])


def render_markdown(report: dict[str, Any], *, max_bytes: int = MAX_MARKDOWN_BYTES) -> str:
    """Render a unified Markdown summary for single-target or multi-target merged reports."""
    refs = report.get("refs") or {}
    base_meta, head_meta = refs.get("baseline") or {}, refs.get("head") or {}
    base_label = escape_md_cell(base_meta.get("label") or base_meta.get("ref") or "baseline", max_len=80)
    head_label = escape_md_cell(head_meta.get("label") or head_meta.get("ref") or "HEAD", max_len=80)
    base_sha = escape_md_cell((base_meta.get("sha") or base_meta.get("git_sha") or "?")[:10], max_len=20)
    head_sha = escape_md_cell((head_meta.get("sha") or head_meta.get("git_sha") or "?")[:10], max_len=20)
    cfg = report.get("config") or {}
    max_reg, ir_threshold, noise_floor_s = _resolve_precision_thresholds(report, float(cfg.get("max_regression_pct", DEFAULT_MAX_REGRESSION_PCT)))

    regressions, noisy_deltas = report.get("regressions"), report.get("noisy_deltas")
    if regressions is None or noisy_deltas is None:
        comp_regs, comp_noisy = analyze_report_findings(report, max_reg)
        regressions = comp_regs if regressions is None else regressions
        noisy_deltas = comp_noisy if noisy_deltas is None else noisy_deltas
    real_regs = [r for r in regressions if r.get("severity") not in ("external_failure", "noise", "info")]
    ext_fails = [r for r in regressions if r.get("severity") == "external_failure"]
    noisy_list = [r for r in (noisy_deltas or []) if isinstance(r, dict)]

    lines: list[str] = [
        "# Forge Benchmark Report", "",
        f"- **Baseline:** `forge {base_label}` (`{base_sha}`)",
        f"- **Head:** `forge {head_label}` (`{head_sha}`)",
        f"- **Regression threshold:** `{max_reg:.1f}%`",
        f"- **Generated:** `{escape_md_cell(report.get('generated_at', ''), max_len=64)}`",
    ]
    if cmp_line := _fmt_compare_tools_line(cfg.get("comparison_tools")):
        lines.append(f"- **Comparison compilers (informational):** {cmp_line}")
    if prec_line := _fmt_precision_tools_line(cfg, ir_threshold, noise_floor_s):
        lines.append(f"- **Precision metrics:** {prec_line}")
    noise_note = f" ({len(noisy_list)} noisy timing delta(s) filtered)" if noisy_list else ""
    if real_regs:
        ext_note = f" (+ {len(ext_fails)} external/env failure(s))" if ext_fails else ""
        lines.append(f"- **Status:** :warning: **{len(real_regs)} regression(s) / failure(s) detected**{ext_note}{noise_note}")
    elif ext_fails:
        lines.append(f"- **Status:** :information_source: **No Forge regressions above threshold** ({len(ext_fails)} external/env failure(s) where `cargo` also failed){noise_note}")
    else:
        lines.append(f"- **Status:** :white_check_mark: **No regressions above threshold**{noise_note}")
    lines.append("")

    if real_regs:
        lines.extend(["## Regressions & Failures", ""])
        _render_md_table(
            lines, ["Target", "Suite", "Metric", "Baseline", "Head", "Delta", "Detail"], ["---", "---", "---", "---", "---", "---:", "---"],
            [[fmt_md_code(r.get("target")), fmt_md_code(r.get("suite")), escape_md_cell(r.get("metric")), escape_md_cell(r.get("baseline")), escape_md_cell(r.get("head")), f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "-", escape_md_cell(r.get("detail") or "")] for r in real_regs],
        )
    if ext_fails:
        lines.extend(["## External / Environment Failures (`cargo` also failed)", ""])
        _render_md_table(
            lines, ["Target", "Suite", "Metric", "Baseline", "Head", "Detail"], ["---", "---", "---", "---", "---", "---"],
            [[fmt_md_code(r.get("target")), fmt_md_code(r.get("suite")), escape_md_cell(r.get("metric")), escape_md_cell(r.get("baseline")), escape_md_cell(r.get("head")), escape_md_cell(r.get("detail") or "")] for r in ext_fails],
        )
    if noisy_list:
        lines.extend(["## Noisy / Insignificant Timing Deltas (informational)", ""])
        fmt_nv = lambda v: _fmt_sec(v, 4) if isinstance(v, (int, float)) else escape_md_cell(v)
        _render_md_table(
            lines, ["Target", "Suite", "Metric", "Baseline", "Head", "Delta", "Filter reason"], ["---", "---", "---", "---", "---", "---:", "---"],
            [[fmt_md_code(r.get("target")), fmt_md_code(r.get("suite")), escape_md_cell(r.get("metric")), fmt_nv(r.get("baseline")), fmt_nv(r.get("head")), f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "-", escape_md_cell(r.get("detail") or "")] for r in noisy_list],
        )

    target_blocks = _report_target_blocks(report, default_target="host")
    for tgt, block in target_blocks.items():
        suites = block.get("suites", {})
        if len(target_blocks) > 1:
            lines.extend([f"## Target: {fmt_md_code(tgt)}", ""])
        if prog := suites.get("programs"):
            _render_programs_md(lines, prog, base_label, head_label, max_reg, ir_threshold, noise_floor_s)
        if kernels := suites.get("kernels"):
            _render_kernels_md(lines, kernels, base_label, head_label, max_reg, noise_floor_s)
        for pname in CARGO_PROJECT_SUITES:
            if sd := suites.get(pname):
                _render_cargo_project_md(lines, pname, sd, base_label, head_label, max_reg, ir_threshold, noise_floor_s)
        if shopify := suites.get("shopify"):
            _render_shopify_md(lines, shopify, base_label, head_label, max_reg, ir_threshold)
        if poq := suites.get("poquelin"):
            _render_poquelin_md(lines, poq, base_label, head_label, max_reg, noise_floor_s)
        if wts := suites.get("worktree-stress"):
            _render_worktree_stress_md(lines, wts, base_label, head_label, max_reg, noise_floor_s)
        if top := suites.get("top500"):
            _render_top500_md(lines, top, base_label, head_label)

    return _cap_markdown_bytes("\n".join(lines).rstrip() + "\n", max_bytes=max_bytes)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified 3-way Forge benchmark runner (cargo vs forge <baseline> vs forge <head>).")
    ap.add_argument("--only", "--suites", dest="suites", default="all", help="Comma-separated suites: programs,kernels,synbench,realworld,shopify,laravel,freya,ripgrep,typst,poquelin,worktree-stress,top500 (or groups: all,core,external,rust-apps)")
    ap.add_argument("--fast", action="store_true", help="Shorthand for --only programs,kernels,synbench,realworld")
    ap.add_argument("--shopify-profiles", default=",".join(DEFAULT_SHOPIFY_PROFILES), help=f"Comma-separated Shopify wasm32-wasip1 profiles (default: {','.join(DEFAULT_SHOPIFY_PROFILES)}; Forge-only: {','.join(SHOPIFY_STD_PROFILES)})")
    ap.add_argument("--baseline", default="", help="Baseline git ref (default: auto-detected latest semver tag)")
    ap.add_argument("--head", default="HEAD", help="Head git ref (default: HEAD)")
    ap.add_argument("--ref", default="", help="Git ref to build when using --build-only-to (defaults to --head / HEAD)")
    ap.add_argument("--baseline-bin-dir", default="", help="Prebuilt baseline Forge artifacts directory")
    ap.add_argument("--head-bin-dir", default="", help="Prebuilt head Forge artifacts directory")
    ap.add_argument("--build-only-to", default="", help="Build forge CLI + plugins into directory and write manifest.json, then exit")
    ap.add_argument("--extra-toolchains", default="", help="Comma-separated extra toolchains to build plugins for (e.g. 1.100.1)")
    ap.add_argument("--toolchain", default="", help="Primary toolchain (default: parsed from rust-toolchain.toml)")
    ap.add_argument("--stable-toolchain", default=DEFAULT_STABLE_TOOLCHAIN, help=f"Stable toolchain for laravel/freya/ripgrep/typst/poquelin (default: {DEFAULT_STABLE_TOOLCHAIN})")
    ap.add_argument("--compare", default="", help="Optional comma-separated informational comparison compilers: cranelift,blaze")
    ap.add_argument("--blaze-bin", default="", help="Path to blaze binary when --compare includes blaze (default: PATH lookup)")
    ap.add_argument("--runtime-runs", type=int, default=DEFAULT_RUNTIME_RUNS, help=f"Number of interleaved runtime runs (default: {DEFAULT_RUNTIME_RUNS})")
    ap.add_argument("--cachegrind", default="auto", choices=("auto", "on", "off"), help="Valgrind Cachegrind Ir mode for core suites (default: auto = Linux x86-64 when installed)")
    ap.add_argument("--cachegrind-timeout", type=int, default=DEFAULT_CACHEGRIND_TIMEOUT, help=f"Per-binary timeout in seconds for Cachegrind Ir runs (default: {DEFAULT_CACHEGRIND_TIMEOUT})")
    ap.add_argument("--max-ir-regression", type=float, default=DEFAULT_MAX_IR_REGRESSION_PCT, help=f"Deterministic regression threshold pct for Cachegrind Ir and Shopify Wasm metrics (default: {DEFAULT_MAX_IR_REGRESSION_PCT})")
    ap.add_argument("--noise-floor-ms", type=float, default=DEFAULT_ABS_NOISE_FLOOR_MS, help=f"Minimum absolute timing delta in ms to flag a regression (default: {DEFAULT_ABS_NOISE_FLOOR_MS})")
    ap.add_argument("--top-crates", type=int, default=DEFAULT_TOP_CRATES, help=f"Number of top crates.io crates (default: {DEFAULT_TOP_CRATES}, max {MAX_TOP_CRATES})")
    ap.add_argument("--shard", default="", help="1-indexed deterministic shard I/N for top500 (e.g. 1/10)")
    ap.add_argument("--top-crates-cache", default="", help="Path to cached top-N crates JSON")
    ap.add_argument("--crate-timeout", type=int, default=DEFAULT_CRATE_TIMEOUT, help=f"Per-crate timeout in seconds (default: {DEFAULT_CRATE_TIMEOUT})")
    ap.add_argument("--time-budget", type=int, default=0, help="Soft time budget in seconds for long suites (top500); 0 = unlimited")
    ap.add_argument("--resume", default="", help="JSONL checkpoint file for resuming top500")
    ap.add_argument("--laravel-dir", default="", help="Optional existing checkout of laravel/rust")
    ap.add_argument("--laravel-ref", default=DEFAULT_LARAVEL_REF, help=f"Git ref/commit for laravel/rust (default: {DEFAULT_LARAVEL_REF[:12]}; empty for default branch HEAD)")
    ap.add_argument("--freya-dir", default="", help="Optional existing checkout of marc2332/freya")
    ap.add_argument("--freya-ref", default=DEFAULT_FREYA_REF, help=f"Git ref/commit for marc2332/freya (default: {DEFAULT_FREYA_REF[:12]}; empty for default branch HEAD)")
    ap.add_argument("--freya-example", default=DEFAULT_FREYA_EXAMPLE, help=f"Freya example target (default: {DEFAULT_FREYA_EXAMPLE})")
    ap.add_argument("--skia-tarball", default="", help="Optional local Skia binaries tarball for Freya")
    ap.add_argument("--ripgrep-dir", default="", help="Optional existing checkout of BurntSushi/ripgrep")
    ap.add_argument("--ripgrep-ref", default=DEFAULT_RIPGREP_REF, help=f"Git ref/commit for BurntSushi/ripgrep (default: {DEFAULT_RIPGREP_REF[:12]}; empty for default branch HEAD)")
    ap.add_argument("--typst-dir", default="", help="Optional existing checkout of typst/typst")
    ap.add_argument("--typst-ref", default=DEFAULT_TYPST_REF, help=f"Git ref/commit for typst/typst (default: {DEFAULT_TYPST_REF[:12]}; empty for default branch HEAD)")
    ap.add_argument("--poquelin-dir", default="", help="Optional existing checkout of poquelin")
    ap.add_argument("--poquelin-ref", default=DEFAULT_POQUELIN_REF, help=f"Git ref/commit for poquelin (default: {DEFAULT_POQUELIN_REF[:12]}; empty for default branch HEAD)")
    ap.add_argument("--poquelin-noop-runs", type=int, default=DEFAULT_POQUELIN_NOOP_RUNS, help=f"No-op build repetitions for poquelin (default: {DEFAULT_POQUELIN_NOOP_RUNS})")
    ap.add_argument("--poquelin-edit-runs", type=int, default=DEFAULT_POQUELIN_EDIT_RUNS, help=f"Body/interface edit repetitions for poquelin (default: {DEFAULT_POQUELIN_EDIT_RUNS})")
    ap.add_argument("--poquelin-test-edit-runs", type=int, default=DEFAULT_POQUELIN_TEST_EDIT_RUNS, help=f"Test edit-build repetitions for poquelin (default: {DEFAULT_POQUELIN_TEST_EDIT_RUNS})")
    ap.add_argument("--worktree-stress-dir", default="", help="Optional existing workspace/repo checkout for worktree-stress (default: built-in 3-crate workspace)")
    ap.add_argument("--worktree-stress-edit-file", default="", help="Optional relative .rs path to edit in custom --worktree-stress-dir")
    ap.add_argument("--worktree-stress-worktrees", type=int, default=DEFAULT_WORKTREE_STRESS_COUNT, help=f"Number of concurrent detached git worktrees for worktree-stress (default: {DEFAULT_WORKTREE_STRESS_COUNT}, range 2..{MAX_WORKTREE_STRESS_COUNT})")
    ap.add_argument("--worktree-stress-cargo-args", default=" ".join(DEFAULT_WORKTREE_STRESS_CARGO_ARGS), help=f"Cargo subcommand and flags for worktree-stress (default: {' '.join(DEFAULT_WORKTREE_STRESS_CARGO_ARGS)!r})")
    ap.add_argument("--rss-sample-ms", type=float, default=DEFAULT_RSS_SAMPLE_INTERVAL_S * 1000.0, help=f"Process-tree RSS sampling interval in ms (default: {int(DEFAULT_RSS_SAMPLE_INTERVAL_S * 1000)})")
    ap.add_argument("--max-regression", type=float, default=DEFAULT_MAX_REGRESSION_PCT, help=f"Regression threshold pct (default: {DEFAULT_MAX_REGRESSION_PCT})")
    ap.add_argument("--fail-on-regression", action="store_true", help="Exit non-zero if any regression exceeds --max-regression")
    ap.add_argument("--json", dest="json_out", default="", help="Write JSON report to path")
    ap.add_argument("--markdown", dest="markdown_out", default="", help="Write Markdown report to path")
    ap.add_argument("--keep", action="store_true", help="Preserve temporary working directory on exit")
    ap.add_argument("--merge", action="append", default=[], help="Merge JSON files/globs/dirs into one unified report")
    return ap


build_parser = build_arg_parser


def _emit_report_outputs(report: dict[str, Any], args: argparse.Namespace) -> int:
    md = render_markdown(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        out_m = Path(args.markdown_out)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    print(md)
    return 2 if (args.fail_on_regression and _has_blocking_regressions(report.get("regressions"))) else 0


def _load_or_build_bundle(
    side: str,
    bin_dir_arg: str,
    ref_arg: str,
    work_dir: Path,
    *,
    explicit_tc: str | None,
    primary_tc: str,
    extra_tcs: list[str],
) -> tuple[dict[str, Any], str]:
    if bin_dir_arg:
        bundle = load_prebuilt_bundle(Path(bin_dir_arg))
        use_arg = bool(ref_arg) if side == "baseline" else bool(ref_arg and ref_arg != "HEAD")
        resolved_ref = validate_git_ref(ref_arg) if use_arg else (bundle["manifest"].get("ref") or ("baseline" if side == "baseline" else "HEAD"))
        return bundle, resolved_ref
    resolved_ref = (
        (validate_git_ref(ref_arg) if ref_arg else detect_latest_semver_tag(ROOT))
        if side == "baseline"
        else validate_git_ref(ref_arg or "HEAD")
    )
    out_dir = work_dir / f"prebuilt-{side}"
    tcs = list(dict.fromkeys([*extra_tcs, primary_tc])) if side == "baseline" else extra_tcs
    build_forge_artifacts(ROOT, resolved_ref, out_dir, work_dir=work_dir, primary_toolchain=explicit_tc, fallback_toolchain=primary_tc, extra_toolchains=tcs)
    return load_prebuilt_bundle(out_dir), resolved_ref


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    max_reg = validate_max_regression_pct(args.max_regression)
    max_ir_reg = validate_max_regression_pct(args.max_ir_regression)
    noise_floor_ms = validate_noise_floor_ms(args.noise_floor_ms)
    noise_floor_s = noise_floor_ms / 1000.0
    cachegrind_mode = validate_cachegrind_mode(args.cachegrind)

    if args.merge:
        combined = merge_reports(
            discover_merge_files(args.merge),
            max_regression_pct=max_reg, max_ir_regression_pct=max_ir_reg, abs_noise_floor_s=noise_floor_s,
        )
        return _emit_report_outputs(combined, args)

    work_dir = Path(tempfile.mkdtemp(prefix="forge-bench-")).resolve()
    os.chmod(work_dir, 0o700)
    try:
        explicit_tc = validate_toolchain(args.toolchain) if args.toolchain else None
        primary_tc = explicit_tc or parse_rust_toolchain_toml(ROOT)
        stable_tc = validate_toolchain(args.stable_toolchain)

        if args.build_only_to:
            manifest = build_forge_artifacts(
                ROOT, validate_git_ref(args.ref or args.head or "HEAD"), Path(args.build_only_to),
                work_dir=work_dir, primary_toolchain=explicit_tc, fallback_toolchain=primary_tc,
                extra_toolchains=[t.strip() for t in args.extra_toolchains.split(",") if t.strip()],
            )
            print(json.dumps(manifest, indent=2))
            return 0

        suites = list(FAST_SUITES) if args.fast else validate_suite_list(args.suites)
        compare = validate_compare_list(args.compare)
        shard = parse_shard_spec(args.shard) if args.shard else None
        if "top500" in suites:
            validate_top_crates(args.top_crates)
        if "worktree-stress" in suites:
            validate_worktree_count(args.worktree_stress_worktrees)
            validate_rss_sample_ms(args.rss_sample_ms)
            if not shlex.split(args.worktree_stress_cargo_args or ""):
                raise ValueError("--worktree-stress-cargo-args must not be empty")
        shopify_profiles = validate_shopify_profiles(args.shopify_profiles) if "shopify" in suites else None
        time_budget_s = args.time_budget if (args.time_budget and args.time_budget > 0) else None

        comparison_tools: dict[str, Any] = {}
        precision_tools: dict[str, Any] = {}
        blaze_bin_path = blaze_seed_home = blaze_error = None
        probe_env = clean_base_env()
        cachegrind_cfg: dict[str, Any] | None = None
        if any(s in suites for s in FAST_SUITES):
            cachegrind_cfg = detect_cachegrind(probe_env, mode=cachegrind_mode, timeout_s=max(1, int(args.cachegrind_timeout)))
            precision_tools["cachegrind"] = {
                "available": bool(cachegrind_cfg["available"]), "mode": cachegrind_cfg["mode"],
                "version": cachegrind_cfg.get("version"), "cache_sim_disabled": bool(cachegrind_cfg.get("cache_sim_disabled")),
                "timeout_s": cachegrind_cfg.get("timeout_s"),
                **({"reason": cachegrind_cfg["reason"]} if cachegrind_cfg.get("reason") else {}),
            }
        if "cranelift" in compare:
            clif_avail, clif_err = is_cranelift_available(primary_tc, probe_env)
            comparison_tools["cranelift"] = {
                "component": "rustc-codegen-cranelift-preview", "toolchain": primary_tc,
                "version": probe_rustc_version(primary_tc, probe_env), "available": clif_avail,
                **({"error": clif_err} if clif_err else {}),
            }
        if "blaze" in compare:
            blaze_bin_path = resolve_blaze_bin(args.blaze_bin or None, probe_env)
            if blaze_bin_path is None:
                blaze_error = f"--blaze-bin {args.blaze_bin!r} not found or not executable" if args.blaze_bin else "blaze binary not found on PATH"
                comparison_tools["blaze"] = {"version": None, "mode": "jit", "available": False, "error": blaze_error}
            else:
                blaze_seed_home, blaze_ver, blaze_error = prepare_blaze_seed_home(blaze_bin_path, work_dir, probe_env)
                comparison_tools["blaze"] = {
                    "version": blaze_ver, "mode": "jit", "available": blaze_seed_home is not None,
                    **({"error": blaze_error} if blaze_error else {}),
                }

        extra_tcs = [t.strip() for t in args.extra_toolchains.split(",") if t.strip()]
        if any(s in suites for s in STABLE_TOOLCHAIN_SUITES) and stable_tc not in extra_tcs and stable_tc != primary_tc:
            extra_tcs.append(stable_tc)

        baseline_bundle, baseline_ref = _load_or_build_bundle("baseline", args.baseline_bin_dir, args.baseline, work_dir, explicit_tc=explicit_tc, primary_tc=primary_tc, extra_tcs=extra_tcs)
        head_bundle, head_ref = _load_or_build_bundle("head", args.head_bin_dir, args.head, work_dir, explicit_tc=explicit_tc, primary_tc=primary_tc, extra_tcs=extra_tcs)

        cmp_kw: dict[str, Any] = {"compare": compare, "blaze_bin": blaze_bin_path, "blaze_seed_home": blaze_seed_home, "blaze_error": blaze_error}
        prec_kw: dict[str, Any] = {"max_regression_pct": max_reg, "abs_noise_floor_s": noise_floor_s}
        suite_results: dict[str, Any] = {}

        def _run_external(name: str, repo_url: str, local_dir: str, ref: str, *, recurse: bool = False, **cargo_kw: Any) -> dict[str, Any]:
            rdir, rerr = clone_or_use_repo(repo_url, local_dir or None, work_dir / f"{name}-origin", ref=ref or None, recurse_submodules=recurse)
            if not rdir:
                return {"status": "skipped", "reason": rerr}
            return run_cargo_project_suite(name, rdir, work_dir, stable_tc, baseline_bundle, head_bundle, runtime_runs=args.runtime_runs, **cargo_kw)

        dispatch: dict[str, Any] = {
            "programs": lambda: run_programs_suite(ROOT, work_dir, primary_tc, baseline_bundle, head_bundle, runtime_runs=args.runtime_runs, cachegrind=cachegrind_cfg, **cmp_kw, **prec_kw),
            "kernels": lambda: run_kernels_suite(ROOT, work_dir, primary_tc, baseline_bundle, head_bundle, runtime_runs=args.runtime_runs, **prec_kw),
            "synbench": lambda: run_cargo_project_suite("synbench", ROOT / "bench" / "compile" / "synbench", work_dir, primary_tc, baseline_bundle, head_bundle, binary_name="synbench", leaf_rel_path="src/main.rs", run_binary=True, run_args=[str(prepare_synbench_input(ROOT, work_dir))], runtime_runs=args.runtime_runs, cachegrind=cachegrind_cfg, **cmp_kw, **prec_kw),
            "realworld": lambda: run_cargo_project_suite("realworld", ROOT / "bench" / "realworld", work_dir, primary_tc, baseline_bundle, head_bundle, binary_name="realworld", leaf_rel_path="src/main.rs", run_binary=True, run_args=[], runtime_runs=args.runtime_runs, cachegrind=cachegrind_cfg, **cmp_kw, **prec_kw),
            "shopify": lambda: run_shopify_suite(ROOT, work_dir, primary_tc, baseline_bundle, head_bundle, profiles=shopify_profiles),
            "laravel": lambda: _run_external("laravel", LARAVEL_REPO_URL, args.laravel_dir, args.laravel_ref, run_binary=False, **cmp_kw),
            "freya": lambda: _run_external("freya", FREYA_REPO_URL, args.freya_dir, args.freya_ref, recurse=True, build_extra_args=["--example", args.freya_example], example_name=args.freya_example, leaf_rel_path=f"examples/{args.freya_example}.rs", run_binary=False, extra_env=prepare_skia_env(work_dir, args.skia_tarball or None), **cmp_kw),
            "ripgrep": lambda: _run_external("ripgrep", RIPGREP_REPO_URL, args.ripgrep_dir, args.ripgrep_ref, build_extra_args=["--locked"], binary_name="rg", leaf_rel_path="crates/core/main.rs", run_binary=True, run_args=["--no-ignore", "--no-config", "--color", "never", "--threads", "1", "--sort", "path", "--count", r"forge_[a-z]+_[0-9]{2,4}", str(prepare_ripgrep_fixture(work_dir))], timeout=900, **prec_kw),
            "typst": lambda: _run_external("typst", TYPST_REPO_URL, args.typst_dir, args.typst_ref, build_extra_args=["--locked", "-p", "typst-cli"], binary_name="typst", leaf_rel_path="crates/typst-cli/src/main.rs", run_binary=True, run_args=["compile", "--format", "svg", "--creation-timestamp", "0", "--ignore-system-fonts", "--jobs", "1", str(prepare_typst_fixture(work_dir)), "-"], timeout=1200, **prec_kw),
            "poquelin": lambda: run_poquelin_suite(work_dir, stable_tc, baseline_bundle, head_bundle, poquelin_dir=args.poquelin_dir or None, poquelin_ref=args.poquelin_ref or None, noop_runs=args.poquelin_noop_runs, edit_runs=args.poquelin_edit_runs, test_edit_runs=args.poquelin_test_edit_runs),
            "worktree-stress": lambda: run_worktree_stress_suite(work_dir, primary_tc, baseline_bundle, head_bundle, stress_dir=args.worktree_stress_dir or None, edit_rel_path=args.worktree_stress_edit_file or None, worktree_count=args.worktree_stress_worktrees, cargo_args=shlex.split(args.worktree_stress_cargo_args), sample_interval_s=validate_rss_sample_ms(args.rss_sample_ms) / 1000.0),
            "top500": lambda: run_top500_suite(work_dir, primary_tc, baseline_bundle, head_bundle, top_n=args.top_crates, shard=shard, cache_path=Path(args.top_crates_cache) if args.top_crates_cache else None, crate_timeout=args.crate_timeout, resume_path=Path(args.resume) if args.resume else None, time_budget_s=time_budget_s),
        }
        for sname in suites:
            if sname in dispatch:
                try:
                    suite_results[sname] = dispatch[sname]()
                except Exception as exc:
                    suite_results[sname] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        bm, hm = baseline_bundle["manifest"], head_bundle["manifest"]
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": {"os": platform.system(), "arch": platform.machine(), "target": host_target_triple(), "cpu_count": os.cpu_count(), "python": platform.python_version()},
            "refs": {
                "baseline": {"label": bm.get("label") or baseline_ref, "ref": bm.get("ref") or baseline_ref, "sha": bm.get("git_sha"), "tag": bm.get("tag"), "target": bm.get("target"), "toolchains": bm.get("toolchains", [])},
                "head": {"label": hm.get("label") or head_ref, "ref": hm.get("ref") or head_ref, "sha": hm.get("git_sha"), "tag": hm.get("tag"), "target": hm.get("target"), "toolchains": hm.get("toolchains", [])},
            },
            "config": {
                "suites": suites, "toolchain": primary_tc, "stable_toolchain": stable_tc,
                "runtime_runs": args.runtime_runs, "max_regression_pct": max_reg,
                "max_ir_regression_pct": max_ir_reg, "abs_noise_floor_ms": noise_floor_ms,
                **({"shopify_profiles": shopify_profiles} if shopify_profiles is not None else {}),
                **({"compare": compare} if compare else {}),
                **({"comparison_tools": comparison_tools} if comparison_tools else {}),
                **({"precision_tools": precision_tools} if precision_tools else {}),
            },
            "suites": suite_results,
        }
        regs, noisy = analyze_report_findings(report, max_reg, max_ir_regression_pct=max_ir_reg, abs_noise_floor_s=noise_floor_s)
        report["regressions"] = regs
        if noisy:
            report["noisy_deltas"] = noisy
        return _emit_report_outputs(report, args)
    finally:
        if args.keep:
            print(f"[forge-bench] kept temp workdir: {work_dir}", file=sys.stderr)
        else:
            freed = cleanup_directory(work_dir)
            print(f"[forge-bench] cleaned temp workdir {work_dir} (freed {format_bytes(freed)} / {freed} bytes)", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
