#!/usr/bin/env python3
"""Unified 3-way Forge benchmark runner: cargo (LLVM) vs forge <baseline> vs forge <head>.

Zero external dependencies (Python 3.10+ stdlib only).

Suites:
  - programs   : bench/programs/*.rs (-Copt-level=3 -Cpanic=abort)
  - kernels    : bench/kernels (20 O3 crypto/hash/SIMD/inflate/auto-vec kernels, 0 fallbacks, checksum parity)
  - synbench   : bench/compile/synbench (cold, warm, no-op, size, runtime, fallbacks)
  - realworld  : bench/realworld (cold, warm, no-op, size, runtime, fallbacks)
  - shopify    : benchmarks/shopify-function (wasm32-wasip1, profiles, size/gzip/instrs/exec/build)
  - laravel-rust: pinned Chirper application (opt-in, see bench/laravel-rust.md)
  - laravel    : https://github.com/laravel/rust.git (stable toolchain)
  - freya      : https://github.com/marc2332/freya.git (CI=true, Skia tarball caching)
  - ripgrep    : https://github.com/BurntSushi/ripgrep.git (stable toolchain, CLI runtime + parity)
  - typst      : https://github.com/typst/typst.git (stable toolchain, SVG compile runtime + parity)
  - poquelin   : https://gitlab.com/akanoa-test/poquelin.git (multi-crate workflow suite)
  - worktree-stress : 4-worktree parallel cold/divergent-edits + first-edit-after-worktree (RSS/disk/store)
  - top500     : Top N crates from crates.io (sharded, resumable, rolling cleanup)

Key modes:
  - Local fast run : bench/bench.py --fast
  - Prebuild stage : bench/bench.py --build-only-to <dir> --ref <ref> --extra-toolchains 1.101.0
  - Sharded CI run : bench/bench.py --only top500 --shard 1/10 --baseline-bin-dir ... --head-bin-dir ...
  - Merge & report : bench/bench.py --merge <glob_or_dir> --markdown summary.md --json combined.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import glob
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import resource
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
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent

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
OPT_IN_SUITES = ("laravel-rust",)
CARGO_PROJECT_SUITES = ("synbench", "realworld", "laravel", "laravel-rust", "freya", "ripgrep", "typst")
FAST_SUITES = ("programs", "kernels", "synbench", "realworld")
RUST_APPS_SUITES = ("ripgrep", "typst")
KERNELS_EXPECTED_NAMES = (
    "sha256",
    "sha512",
    "sha1",
    "blake3",
    "memchr",
    "chacha20_rng_fill",
    "chacha20_cipher",
    "xxh3_64",
    "xxh3_128",
    "ahash",
    "crc32",
    "ed25519_mul",
    "inflate",
    "av_sum_u32",
    "av_fold_u32",
    "av_for_sum_u32",
    "av_max_u32",
    "av_min_u32",
    "av_sum_u8",
    "av_sum_u8_widen_u32",
)
ALL_COMPARE_COMPILERS = ("cranelift", "blaze")
DEFAULT_STABLE_TOOLCHAIN = "1.101.0"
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

SHOPIFY_TARGET = "wasm32-wasip1"
SHOPIFY_SIZE_LIMIT = 256 * 1024
SHOPIFY_INSTR_LIMIT = 11_000_000
SHOPIFY_CART_SIZES = (3, 50, 200)
SHOPIFY_PROFILES: dict[str, dict[str, str]] = {
    "O3": {"OPT_LEVEL": "3", "LTO": "false"},
    "O3+LTO": {"OPT_LEVEL": "3", "LTO": "fat"},
    "Os+LTO": {"OPT_LEVEL": "s", "LTO": "fat"},
    "Oz": {"OPT_LEVEL": "z", "LTO": "false"},
    "Oz+LTO": {"OPT_LEVEL": "z", "LTO": "fat"},
}
SHOPIFY_STD_PROFILES: dict[str, str] = {
    "O3+LTO+std": "O3+LTO",
    "Oz+LTO+std": "Oz+LTO",
}
DEFAULT_SHOPIFY_PROFILES = tuple(SHOPIFY_PROFILES.keys())
SHOPIFY_CONFIG: dict[str, Any] = {
    "tiers": [
        {"minQty": 2, "percentBp": 500},
        {"minQty": 5, "percentBp": 1000},
        {"minQty": 10, "percentBp": 1500},
        {"minQty": 25, "percentBp": 2000},
    ],
    "vipTag": "vip",
    "vipBonusBp": 200,
    "excludedTags": ["gift-card", "final-sale"],
    "maxDiscountCents": 50000,
}
SHOPIFY_VENDORS = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark"]
SHOPIFY_TAGS = ["summer", "new", "gift-card", "final-sale", "bundle", "eco", "limited"]

LARAVEL_RUST_REPO_URL = "https://github.com/laravel/laravel-framework-benchmarking-2026.git"
DEFAULT_LARAVEL_RUST_REF = "820bd6cde24f4b7cd7d0956874f724309ea0cb3e"
LARAVEL_REPO_URL = "https://github.com/laravel/rust.git"
# Pinned laravel/rust v0.4.0 release commit (laravel-rust 0.4 on crates.io).
DEFAULT_LARAVEL_REF = "7ea488936809e5f708c9a137fec987337a674cbc"
FREYA_REPO_URL = "https://github.com/marc2332/freya.git"
# Pinned marc2332/freya commit (includes examples/component_button.rs).
DEFAULT_FREYA_REF = "062d979192a267a8693052f345eebc72e2748749"
POQUELIN_REPO_URL = "https://gitlab.com/akanoa-test/poquelin.git"
# Pinned poquelin commit (branch 001-durable-workflow-engine, rust-toolchain 1.100.1).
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
# Single-sample wall time and 50ms-sampled parallel peak RSS in worktree-stress
# have higher run-to-run jitter on shared CI runners than multi-run medians.
# Combined disk remains strict (deterministic), while single-sample wall/RSS
# require a wider margin and route smaller deltas to informational noisy_deltas.
WORKTREE_STRESS_WALL_REGRESSION_PCT = 20.0
WORKTREE_STRESS_WALL_NOISE_FLOOR_S = 0.25
WORKTREE_STRESS_RSS_REGRESSION_PCT = 20.0
WORKTREE_STRESS_RSS_FLOOR_BYTES = 64 * 1024 * 1024
WORKTREE_STRESS_EDIT_REL_PATH = "crates/wt-engine/src/lib.rs"
WORKTREE_STRESS_EDIT_NEEDLE = 'format!("wt-engine: {}", "wt-engine-body-base")'
RIPGREP_REPO_URL = "https://github.com/BurntSushi/ripgrep.git"
# Pinned BurntSushi/ripgrep 16.0.0 release commit (MSRV 1.96, builds cleanly on 1.100.1).
DEFAULT_RIPGREP_REF = "669cb4c755db20b26c3af3d923c042ae224c7496"
TYPST_REPO_URL = "https://github.com/typst/typst.git"
# Pinned typst/typst v0.15.1 release commit (MSRV 1.92, builds cleanly on 1.100.1).
DEFAULT_TYPST_REF = "9dfd3a08500b7896045f907433cf7b4b02434fad"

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
WHOLE_BUILD_FALLBACK_RE = re.compile(
    r"^forge:\s+warning:\s+(.+?):\s+compiling everything with LLVM",
    re.M,
)
FORGE_VERBOSE_LINE_RE = re.compile(
    r"^forge:\s+(hit|miss|cc-hit|cc-miss)\s+(\S+)\s+(\d+)\s+(\d+)(?:\s+(.*))?$",
    re.M,
)
FORGE_SUMMARY_LINE_RE = re.compile(
    r"^forge:\s+(\d+)\s+units?\s+from\s+the\s+store"
    r"(?:\s+\(([^;)]+);\s*([0-9.]+)\s*s\s+of\s+rustc\s+skipped\))?"
    r",\s+(\d+)\s+compiled\s+\((\d+)\s+added\s+to\s+the\s+store\)",
    re.M,
)
HUMAN_BYTES_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\b", re.I)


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
    if ref.endswith(".") or ref.endswith("/") or ref.endswith(".lock"):
        raise ValueError(f"invalid git ref (forbidden suffix): {ref!r}")
    return ref


def validate_toolchain(tc: str) -> str:
    """Validate a rustup toolchain specifier."""
    if not tc or tc.startswith("-") or not re.match(r"^[A-Za-z0-9._+-]{1,128}$", tc):
        raise ValueError(f"invalid toolchain name: {tc!r}")
    return tc


def validate_max_regression_pct(val: float) -> float:
    """Validate regression threshold: must be finite and non-negative."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"invalid max_regression_pct (must be finite and >= 0): {val!r}")
    return float(val)


def validate_noise_floor_ms(val: float) -> float:
    """Validate absolute timing noise floor in milliseconds: must be finite and >= 0."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"invalid noise_floor_ms (must be finite and >= 0): {val!r}")
    return float(val)


def validate_cachegrind_mode(mode: str) -> str:
    """Validate --cachegrind mode: auto, on, or off."""
    val = (mode or "auto").strip().lower()
    if val not in ("auto", "on", "off"):
        raise ValueError(f"invalid cachegrind mode (expected auto, on, or off): {mode!r}")
    return val


def validate_top_crates(count: int) -> int:
    """Validate top_crates count (bounded to 1..=MAX_TOP_CRATES)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > MAX_TOP_CRATES:
        raise ValueError(f"invalid top_crates (must be 1..={MAX_TOP_CRATES}): {count!r}")
    return count


def validate_worktree_count(count: int) -> int:
    """Validate worktree-stress concurrent worktree count (bounded to 2..=MAX_WORKTREE_STRESS_COUNT)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 2 or count > MAX_WORKTREE_STRESS_COUNT:
        raise ValueError(f"invalid worktree count (must be 2..={MAX_WORKTREE_STRESS_COUNT}): {count!r}")
    return count


def validate_rss_sample_ms(val: float) -> float:
    """Validate RSS process-tree sampling interval in milliseconds (10..=5000 ms)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 10.0 or val > 5000.0:
        raise ValueError(f"invalid rss_sample_ms (must be finite and 10..=5000): {val!r}")
    return float(val)


def escape_md_cell(text: Any, *, max_len: int = 300) -> str:
    """Escape untrusted text for safe inclusion in a Markdown table cell."""
    if text is None:
        return ""
    s = strip_ansi(str(text))
    s = re.sub(r"[\r\n]+", " ", s).strip()
    if max_len > 0 and len(s) > max_len:
        s = s[: max_len - 3] + "..."
    s = s.replace("\\", "\\\\")
    for ch in ("|", "[", "]", "<", ">", "`", "!"):
        s = s.replace(ch, f"\\{ch}")
    return s


def fmt_md_code(text: Any, *, max_len: int = 120) -> str:
    """Format an identifier as inline code if safe, else escape as plain cell text."""
    if text is None:
        return "-"
    s = strip_ansi(str(text)).strip()
    if not s:
        return "-"
    if len(s) <= max_len and SAFE_MD_CODE_RE.match(s):
        return f"`{s}`"
    return escape_md_cell(s, max_len=max_len)


def validate_suite_list(raw: str) -> list[str]:
    if not raw or raw.strip().lower() == "all":
        return list(ALL_SUITES)
    out: list[str] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s == "all":
            out.extend(c for c in ALL_SUITES if c not in out)
            continue
        if s == "core":
            for c in FAST_SUITES:
                if c not in out:
                    out.append(c)
            continue
        if s == "external":
            for c in ("laravel", "freya"):
                if c not in out:
                    out.append(c)
            continue
        if s == "rust-apps":
            for c in RUST_APPS_SUITES:
                if c not in out:
                    out.append(c)
            continue
        if s not in ALL_SUITES + OPT_IN_SUITES:
            raise ValueError(f"unknown suite {s!r}; valid suites: {', '.join(ALL_SUITES + OPT_IN_SUITES)}")
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError("empty suite selection")
    return out


def needs_stable_toolchain(suites: list[str]) -> bool:
    return any(s in suites for s in ("laravel", "laravel-rust", "freya", "ripgrep", "typst", "poquelin"))


def validate_shopify_profiles(raw: str) -> list[str]:
    """Validate comma-separated Shopify wasm32-wasip1 profiles."""
    if not raw or not raw.strip():
        return list(DEFAULT_SHOPIFY_PROFILES)
    valid_all = set(SHOPIFY_PROFILES.keys()) | set(SHOPIFY_STD_PROFILES.keys())
    out: list[str] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if p not in valid_all:
            valid_list = ", ".join([*SHOPIFY_PROFILES.keys(), *SHOPIFY_STD_PROFILES.keys()])
            raise ValueError(f"unknown Shopify profile {p!r}; valid profiles: {valid_list}")
        if p not in out:
            out.append(p)
    if not out:
        raise ValueError("empty Shopify profile selection")
    return out


def validate_compare_list(raw: str) -> list[str]:
    """Validate comma-separated optional comparison compilers (cranelift, blaze)."""
    if not raw or not raw.strip():
        return []
    out: list[str] = []
    for part in raw.split(","):
        c = part.strip().lower()
        if not c:
            continue
        if c not in ALL_COMPARE_COMPILERS:
            valid_list = ", ".join(ALL_COMPARE_COMPILERS)
            raise ValueError(f"unknown comparison compiler {c!r}; valid: {valid_list}")
        if c not in out:
            out.append(c)
    return out


def parse_shard_spec(spec: str) -> tuple[int, int]:
    """Parse 1-indexed shard spec 'I/N'."""
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", spec)
    if not m:
        raise ValueError(f"invalid --shard {spec!r}; expected I/N (e.g. 1/10)")
    idx, total = int(m.group(1)), int(m.group(2))
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"invalid --shard {spec!r}; require 1 <= I <= N and N >= 1")
    return idx, total


def shard_items(items: list[Any], shard_index: int, shard_count: int) -> list[Any]:
    """Deterministically partition items into shard_count shards (1-indexed).

    Uses round-robin assignment so rank-ordered inputs (like crates.io top-500
    sorted by downloads) balance heavy crates evenly across all shards while
    covering every item exactly once with zero overlap and zero gaps.
    """
    if shard_count < 1 or shard_index < 1 or shard_index > shard_count:
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    return [item for i, item in enumerate(items) if (i % shard_count) == (shard_index - 1)]


def host_target_triple() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch_map = {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "arm64": "aarch64",
        "aarch64": "aarch64",
    }
    arch = arch_map.get(machine, machine)
    if sys_name == "darwin":
        return f"{arch}-apple-darwin"
    if sys_name == "linux":
        return f"{arch}-unknown-linux-gnu"
    if sys_name == "windows":
        return f"{arch}-pc-windows-gnu"
    return f"{arch}-unknown-{sys_name}"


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
    text = tc_file.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'^\s*channel\s*=\s*"([^"]+)"', text, re.M)
    if m:
        return m.group(1).strip()
    return "nightly"


def clean_base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean subprocess environment with $HOME/.cargo/bin prepended to PATH."""
    env = dict(os.environ)
    for var in (
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_BUILD_DIR",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "FORGE_BACKEND",
        "FORGE_HOME",
        "FORGE_STORE",
        "RUSTC_BOOTSTRAP",
        "CARGO_PROFILE_RELEASE_CODEGEN_BACKEND",
        "CARGO_PROFILE_DEV_CODEGEN_BACKEND",
    ):
        env.pop(var, None)
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    current_path = env.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p and p != cargo_bin]
    env["PATH"] = os.pathsep.join([cargo_bin] + parts)
    env["CARGO_TERM_COLOR"] = "never"
    env["NO_COLOR"] = "1"
    if extra:
        env.update(extra)
    return env


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.lstat().st_size
            except OSError:
                pass
    return total


def measure_disk_usage(paths: Path | list[Path] | tuple[Path, ...]) -> dict[str, int]:
    """Measure apparent size (``st_size``) and allocated disk blocks (``st_blocks * 512``).

    Deduplicates hardlinked inodes by ``(st_dev, st_ino)`` across all supplied
    paths so multi-directory totals (e.g. checkout1 + checkout2 + FORGE_HOME)
    avoid double-counting hardlinked files; copy-on-write reflinks / clonefile
    copies have distinct inodes and their shared extents are counted once per
    file. Symlinks are measured via ``lstat`` and never followed.
    """
    path_list = [paths] if isinstance(paths, Path) else list(paths)
    apparent = 0
    allocated = 0
    unique_inodes: set[tuple[int, int]] = set()
    file_count = 0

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
            if blocks is not None:
                allocated += int(blocks) * 512
            else:
                allocated += int(st.st_size)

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
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def cleanup_directory(path: Path) -> int:
    """Remove a directory tree safely and return exact bytes freed."""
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
    """Run a command in its own process group and measure wall and per-child CPU seconds.

    Uses ``os.wait4`` when available (Linux & macOS) so ``utime_s`` + ``stime_s``
    are measured strictly for this child (and its reaped descendants), making CPU
    timing thread-safe and unaffected by hypervisor CPU steal or sibling processes.
    On timeout, kills the entire process group (SIGTERM then SIGKILL) so child
    processes (such as rustc/linker workers) never leak or race directory cleanup.
    """
    use_wait4 = hasattr(os, "wait4") and hasattr(os, "waitstatus_to_exitcode")
    r0 = None if use_wait4 else resource.getrusage(resource.RUSAGE_CHILDREN)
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
                if sig == signal.SIGKILL:
                    proc.kill()
                else:
                    proc.terminate()
            except OSError:
                pass

    utime = 0.0
    stime = 0.0
    if use_wait4:
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        drain_errors: list[BaseException] = []
        wait_state: dict[str, Any] = {}

        def _drain(stream: Any, sink: list[bytes]) -> None:
            if stream is None:
                return
            try:
                fd: int | None = None
                try:
                    fd = stream.fileno()
                except (AttributeError, OSError, ValueError):
                    fd = None
                if fd is not None:
                    while True:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        sink.append(chunk)
                else:
                    read_fn = getattr(stream, "read1", stream.read)
                    while True:
                        chunk = read_fn(65536)
                        if not chunk:
                            break
                        if isinstance(chunk, bytes):
                            sink.append(chunk)
                        else:
                            sink.append(str(chunk).encode("utf-8", errors="replace"))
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
        end_t = wait_state.get("end_t") or time.perf_counter()
        wall = max(0.0, end_t - t0)
        ru = wait_state.get("rusage")
        if ru is not None:
            utime = max(0.0, float(ru.ru_utime))
            stime = max(0.0, float(ru.ru_stime))
        cpu = utime + stime
    else:
        try:
            out_b, err_b = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
            _kill_group(signal.SIGTERM)
            try:
                out_b, err_b = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                _kill_group(signal.SIGKILL)
                out_b, err_b = proc.communicate()
            stdout = (out_b or b"").decode("utf-8", errors="replace")
            stderr = f"{(err_b or b'').decode('utf-8', errors='replace')}\n[timeout after {timeout}s]"
        except BaseException:
            _kill_group(signal.SIGKILL)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            raise
        else:
            stdout = (out_b or b"").decode("utf-8", errors="replace")
            stderr = (err_b or b"").decode("utf-8", errors="replace")
        wall = max(0.0, time.perf_counter() - t0)
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        assert r0 is not None
        utime = max(0.0, float(r1.ru_utime - r0.ru_utime))
        stime = max(0.0, float(r1.ru_stime - r0.ru_stime))
        cpu = utime + stime

    return {
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall,
        "cpu_s": cpu,
        "utime_s": utime,
        "stime_s": stime,
        "stdout": stdout,
        "stderr": stderr,
    }


def parse_forge_fallbacks(output: str) -> dict[str, Any]:
    """Parse Forge stderr/output for LLVM fallback warnings."""
    clean = strip_ansi(output or "")
    seen: dict[str, dict[str, Any]] = {}
    for pattern in FALLBACK_PATTERNS:
        for m in pattern.finditer(clean):
            krate = m.group(1).strip()
            reason = (m.group(2) or "").strip()
            earlier = bool(m.group(3)) if m.lastindex and m.lastindex >= 3 else False
            if krate not in seen:
                seen[krate] = {"crate": krate, "reason": reason, "earlier": earlier}

    # Also catch verbose log lines ("forge:   fallback <crate> ...") if warnings were suppressed.
    for m in re.finditer(r"^forge:\s+fallback\s+(\S+)\s+\d+\s+\d+\s+(.*)$", clean, re.M):
        krate = m.group(1).strip()
        reason = m.group(2).strip()
        if krate not in seen:
            seen[krate] = {"crate": krate, "reason": reason, "earlier": False}

    whole_match = WHOLE_BUILD_FALLBACK_RE.search(clean)
    whole_build = bool(whole_match)
    whole_reason = whole_match.group(1).strip() if whole_match else None
    crates = list(seen.values())
    count = len(crates)
    if whole_build and count == 0:
        count = 1
    return {
        "count": count,
        "whole_build_fallback": whole_build,
        "whole_build_reason": whole_reason,
        "crates": crates,
    }


def _parse_human_bytes(text: str) -> int:
    """Parse a human-readable size string like ``1.59 GB`` or ``512 kB`` into bytes.

    SI units (``kB``/``MB``/``GB``/``TB``) use powers of 1000 to match
    ``forge-tool::store::human``; IEC units (``KiB``/``MiB``/``GiB``/``TiB``)
    use powers of 1024.
    """
    m = HUMAN_BYTES_RE.search(text or "")
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2).lower()
    scale = {
        "b": 1,
        "kb": 10**3,
        "kib": 1024,
        "mb": 10**6,
        "mib": 1024**2,
        "gb": 10**9,
        "gib": 1024**3,
        "tb": 10**12,
        "tib": 1024**4,
    }.get(unit, 1)
    return int(round(val * scale))


def parse_forge_store_stats(output: str) -> dict[str, Any]:
    """Parse Forge store hit/miss and transfer-mode (clone/hardlink/copy) breakdown.

    Prefers per-unit lines emitted when ``FORGE_VERBOSE=1`` is set
    (``forge:   hit <crate> <bytes> <ms> <method>`` / ``forge:   miss ...``) and
    falls back to the standard ``forge: N units from the store (...)`` summary line
    if verbose per-unit lines are absent.
    """
    clean = strip_ansi(output or "")
    hits = 0
    misses = 0
    stored = 0
    hits_clone = 0
    hits_hardlink = 0
    hits_copy = 0
    hits_other = 0
    hit_bytes_total = 0
    hit_bytes_clone = 0
    hit_bytes_hardlink = 0
    hit_bytes_copy = 0
    hit_bytes_other = 0
    hit_rustc_ms_saved = 0
    native_hits = 0
    native_misses = 0
    saw_verbose = False

    for m in FORGE_VERBOSE_LINE_RE.finditer(clean):
        saw_verbose = True
        kind = m.group(1)
        nbytes = int(m.group(3))
        ms = int(m.group(4))
        detail = (m.group(5) or "").strip().lower()
        if kind == "hit":
            hits += 1
            hit_bytes_total += nbytes
            hit_rustc_ms_saved += ms
            tokens = detail.split()
            if "hardlink" in detail or "hardlinked" in detail or (tokens and tokens[0] == "link"):
                hits_hardlink += 1
                hit_bytes_hardlink += nbytes
            elif "clone" in detail or "reflink" in detail:
                hits_clone += 1
                hit_bytes_clone += nbytes
            elif "copy" in detail or "copied" in detail:
                hits_copy += 1
                hit_bytes_copy += nbytes
            else:
                hits_other += 1
                hit_bytes_other += nbytes
        elif kind == "miss":
            misses += 1
            if detail.startswith("stored"):
                stored += 1
        elif kind == "cc-hit":
            native_hits += 1
        elif kind == "cc-miss":
            native_misses += 1

    source = "verbose" if saw_verbose else "none"
    if not saw_verbose:
        for sm in FORGE_SUMMARY_LINE_RE.finditer(clean):
            source = "summary"
            s_hits = int(sm.group(1))
            s_paren = (sm.group(2) or "").lower()
            s_skip_s = float(sm.group(3)) if sm.group(3) else 0.0
            s_misses = int(sm.group(4))
            s_stored = int(sm.group(5))
            s_bytes = _parse_human_bytes(s_paren)
            hits += s_hits
            misses += s_misses
            stored += s_stored
            hit_bytes_total += s_bytes
            hit_rustc_ms_saved += int(round(s_skip_s * 1000.0))
            if s_hits > 0:
                if "hardlink" in s_paren:
                    hits_hardlink += s_hits
                    hit_bytes_hardlink += s_bytes
                elif "clone" in s_paren or "reflink" in s_paren:
                    hits_clone += s_hits
                    hit_bytes_clone += s_bytes
                elif "copy" in s_paren or "copied" in s_paren:
                    hits_copy += s_hits
                    hit_bytes_copy += s_bytes
                else:
                    hits_other += s_hits
                    hit_bytes_other += s_bytes

    total_units = hits + misses
    hit_rate_pct = round(100.0 * hits / total_units, 2) if total_units > 0 else None
    return {
        "hits": hits,
        "misses": misses,
        "stored": stored,
        "hit_rate_pct": hit_rate_pct,
        "hits_clone": hits_clone,
        "hits_hardlink": hits_hardlink,
        "hits_copy": hits_copy,
        "hits_other": hits_other,
        "hit_bytes_total": hit_bytes_total,
        "hit_bytes_clone": hit_bytes_clone,
        "hit_bytes_hardlink": hit_bytes_hardlink,
        "hit_bytes_copy": hit_bytes_copy,
        "hit_bytes_other": hit_bytes_other,
        "hit_rustc_ms_saved": hit_rustc_ms_saved,
        "native_hits": native_hits,
        "native_misses": native_misses,
        "source": source,
    }


def merge_forge_store_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum multiple ``parse_forge_store_stats`` dicts across parallel workers/runs."""
    int_keys = (
        "hits",
        "misses",
        "stored",
        "hits_clone",
        "hits_hardlink",
        "hits_copy",
        "hits_other",
        "hit_bytes_total",
        "hit_bytes_clone",
        "hit_bytes_hardlink",
        "hit_bytes_copy",
        "hit_bytes_other",
        "hit_rustc_ms_saved",
        "native_hits",
        "native_misses",
    )
    acc = {k: 0 for k in int_keys}
    sources: set[str] = set()
    for st in stats_list:
        if not isinstance(st, dict):
            continue
        for k in int_keys:
            acc[k] += int(st.get(k) or 0)
        src = st.get("source")
        if src and src != "none":
            sources.add(str(src))
    total_units = acc["hits"] + acc["misses"]
    source = "verbose" if "verbose" in sources else ("summary" if "summary" in sources else "none")
    return {
        **acc,
        "hit_rate_pct": round(100.0 * acc["hits"] / total_units, 2) if total_units > 0 else None,
        "source": source,
    }


def _is_rustc_comm(comm: str) -> bool:
    """Return True if a process command name corresponds to a ``rustc`` compiler process."""
    name = os.path.basename((comm or "").strip().strip("()")).lower()
    return name in ("rustc", "rustc.exe")


def _compute_tree_metrics(
    root_pids: set[int],
    proc_table: dict[int, tuple[int, int, int, str]],
) -> tuple[int, int, int]:
    """Given ``pid -> (ppid, pgid, rss_bytes, comm)``, compute ``(total_rss, rustc_count, proc_count)``.

    Matches every process reachable via PPID descent from ``root_pids`` OR sharing a
    process group with any root PID (catching reparented descendants in ``start_new_session``
    process groups).
    """
    if not root_pids or not proc_table:
        return (0, 0, 0)
    children_by_ppid: dict[int, list[int]] = {}
    matched: set[int] = set()
    for pid, (ppid, pgid, _rss, _comm) in proc_table.items():
        children_by_ppid.setdefault(ppid, []).append(pid)
        if pid in root_pids or pgid in root_pids:
            matched.add(pid)

    queue: list[int] = list(root_pids | matched)
    visited: set[int] = set(queue)
    while queue:
        cur = queue.pop()
        for child in children_by_ppid.get(cur, ()):
            if child not in visited:
                visited.add(child)
                queue.append(child)
            matched.add(child)

    matched_live = [p for p in matched if p in proc_table]
    total_rss = sum(max(0, proc_table[p][2]) for p in matched_live)
    rustc_count = sum(1 for p in matched_live if _is_rustc_comm(proc_table[p][3]))
    return (total_rss, rustc_count, len(matched_live))


def _snapshot_linux_procfs(
    proc_root: Path = Path("/proc"),
    *,
    page_size: int | None = None,
) -> dict[int, tuple[int, int, int, str]]:
    """Lightweight Linux ``/proc`` scan returning ``pid -> (ppid, pgid, rss_bytes, comm)``."""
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
        pid = int(ent.name)
        try:
            raw = (Path(ent.path) / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lp = raw.find("(")
        rp = raw.rfind(")")
        if lp < 0 or rp <= lp:
            continue
        comm = raw[lp + 1 : rp]
        rest = raw[rp + 2 :].split()
        if len(rest) < 22:
            continue
        try:
            ppid = int(rest[1])
            pgid = int(rest[2])
            rss_pages = max(0, int(rest[21]))
        except ValueError:
            continue
        table[pid] = (ppid, pgid, rss_pages * page_size, comm)
    return table


def _parse_macos_ps_output(text: str) -> dict[int, tuple[int, int, int, str]]:
    """Parse ``ps -axo pid=,ppid=,pgid=,rss=,comm=`` output into ``pid -> (ppid, pgid, rss_bytes, comm)``."""
    table: dict[int, tuple[int, int, int, str]] = {}
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            pgid = int(parts[2])
            rss_kb = max(0, int(parts[3]))
        except ValueError:
            continue
        table[pid] = (ppid, pgid, rss_kb * 1024, parts[4].strip())
    return table


def _snapshot_macos_ps() -> dict[int, tuple[int, int, int, str]]:
    """Sample process tree RSS and commands via ``ps`` on macOS/BSD."""
    try:
        res = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,pgid=,rss=,comm="],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if res.returncode != 0:
        return {}
    return _parse_macos_ps_output(res.stdout)


class ProcessTreeSampler:
    """Lightweight background sampler for combined process-tree RSS and concurrent ``rustc`` count.

    Uses direct ``/proc/<pid>/stat`` scanning on Linux (zero subprocess overhead) and
    ``ps -axo pid=,ppid=,pgid=,rss=,comm=`` on macOS/BSD at ``interval_s`` (default 50 ms).
    """

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_RSS_SAMPLE_INTERVAL_S,
        snapshot_fn: Any = None,
        sampler_name: str | None = None,
    ) -> None:
        self._interval_s = max(0.01, float(interval_s))
        if snapshot_fn is not None:
            self._snapshot_fn = snapshot_fn
            self._sampler_name = sampler_name or "custom"
        elif sys.platform.startswith("linux") and Path("/proc").is_dir():
            self._snapshot_fn = _snapshot_linux_procfs
            self._sampler_name = "procfs"
        elif sys.platform == "darwin" or shutil.which("ps"):
            self._snapshot_fn = _snapshot_macos_ps
            self._sampler_name = "ps"
        else:
            self._snapshot_fn = None
            self._sampler_name = "none"

        self._lock = threading.Lock()
        self._root_pids: set[int] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss_bytes = 0
        self._peak_rustc = 0
        self._peak_procs = 0
        self._samples = 0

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
            if rss_bytes > self._peak_rss_bytes:
                self._peak_rss_bytes = rss_bytes
            if rustc_cnt > self._peak_rustc:
                self._peak_rustc = rustc_cnt
            if proc_cnt > self._peak_procs:
                self._peak_procs = proc_cnt
        return (rss_bytes, rustc_cnt, proc_cnt)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            self._stop_event.wait(self._interval_s)

    def start(self) -> "ProcessTreeSampler":
        if self._snapshot_fn is None or self._thread is not None:
            return self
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

    def __enter__(self) -> "ProcessTreeSampler":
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
    """Run multiple commands concurrently and measure batch wall time, CPU sum, and peak tree RSS."""
    if not specs:
        return {
            "wall_s": 0.0,
            "workers": [],
            "rss": {
                "peak_rss_bytes": None,
                "peak_concurrent_rustc": 0,
                "peak_concurrent_procs": 0,
                "rss_samples": 0,
                "rss_sampler": "none",
            },
        }

    active_sampler = sampler if sampler is not None else ProcessTreeSampler(interval_s=sample_interval_s)
    barrier = threading.Barrier(len(specs)) if len(specs) > 1 else None

    def _run_one(spec: dict[str, Any]) -> dict[str, Any]:
        if barrier is not None:
            try:
                barrier.wait(timeout=10.0)
            except threading.BrokenBarrierError:
                pass
        return run_timed(
            spec["cmd"],
            cwd=spec.get("cwd"),
            env=spec.get("env"),
            timeout=timeout,
            on_spawn=active_sampler.add_root_pid,
        )

    active_sampler.start()
    t0 = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as pool:
            futures = [pool.submit(_run_one, spec) for spec in specs]
            workers = [fut.result() for fut in futures]
    finally:
        batch_wall_s = max(0.0, time.perf_counter() - t0)
        rss_info = active_sampler.stop()

    return {
        "wall_s": batch_wall_s,
        "workers": workers,
        "rss": rss_info,
    }


def extract_error_snippet(output: str, max_chars: int = 500) -> str:
    """Extract a concise, readable error snippet from build/test stderr/stdout."""
    clean = strip_ansi(output or "").strip()
    if not clean:
        return ""
    lines = [ln.rstrip() for ln in clean.splitlines() if ln.strip()]
    priority = [
        ln
        for ln in lines
        if re.search(
            r"^(error(\[E\d+\])?:|forge:\s+(warning|error):|thread .* panicked|fatal:|FAILED:|\[timeout)",
            ln.strip(),
            re.I,
        )
    ]
    chosen = priority[-6:] if priority else lines[-6:]
    joined = "; ".join(chosen)
    if len(joined) > max_chars:
        return joined[: max_chars - 3] + "..."
    return joined


def stripped_size_bytes(binary_path: Path, scratch_dir: Path) -> int | None:
    """Return stripped size of a binary by stripping a temporary copy."""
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
            # Fallback to plain strip
            res = subprocess.run([strip_bin, str(copy_path)], capture_output=True)
        if res.returncode == 0 and copy_path.is_file():
            return copy_path.stat().st_size
    except OSError:
        return None
    finally:
        copy_path.unlink(missing_ok=True)
    return None


def measure_rust_text_size(binary_path: Path) -> int | None:
    """Estimate Rust .text code size via llvm-nm/nm symbol sizes, or total .text via llvm-size/size."""
    if not binary_path.is_file():
        return None
    nm_bin = shutil.which("llvm-nm") or shutil.which("nm")
    if nm_bin and platform.system() != "Darwin":
        res = subprocess.run(
            [nm_bin, "--print-size", "--size-sort", "--radix=d", str(binary_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            rust_bytes = 0
            found_any = False
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[2] in ("t", "T"):
                    sym = parts[3]
                    if sym.startswith("_RN") or sym.startswith("_ZN") or "rust" in sym.lower():
                        try:
                            rust_bytes += int(parts[1])
                            found_any = True
                        except ValueError:
                            pass
            if found_any:
                return rust_bytes
    size_bin = shutil.which("llvm-size") or shutil.which("size")
    if size_bin:
        res = subprocess.run([size_bin, "-A", str(binary_path)], capture_output=True, text=True)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] in (".text", "__text", "__TEXT"):
                    try:
                        return int(parts[1])
                    except ValueError:
                        pass
    return None


# ---------------------------------------------------------------------------
# Git & Forge build / artifact management
# ---------------------------------------------------------------------------


def git_run(repo_root: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def detect_latest_semver_tag(repo_root: Path) -> str:
    """Auto-detect latest semver git tag (preferring v*.*.*, fallback to git describe --tags --abbrev=0)."""
    res = git_run(repo_root, ["describe", "--tags", "--match", "v[0-9]*", "--abbrev=0"], check=False)
    if res.returncode == 0 and res.stdout.strip():
        return validate_git_ref(res.stdout.strip())
    res = git_run(repo_root, ["describe", "--tags", "--abbrev=0"], check=False)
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
            repo_root,
            ["rev-parse", "--verify", "--end-of-options", f"origin/{safe_ref}^{{commit}}"],
            check=False,
        )
        if res_origin.returncode == 0:
            return res_origin.stdout.strip()
    raise RuntimeError(f"cannot resolve git ref {safe_ref!r}: {res.stderr.strip()}")


def resolve_exact_tag(repo_root: Path, sha: str) -> str | None:
    res = git_run(repo_root, ["describe", "--tags", "--exact-match", sha], check=False)
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return None


def installed_toolchains(env: dict[str, str]) -> list[str]:
    res = subprocess.run(["rustup", "toolchain", "list"], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        return []
    return [line.split()[0] for line in res.stdout.splitlines() if line.strip()]


def ensure_toolchain_installed(toolchain: str, env: dict[str, str], components: tuple[str, ...] = ("rustc-dev", "llvm-tools", "rust-src")) -> bool:
    safe_tc = validate_toolchain(toolchain)
    existing = installed_toolchains(env)
    if any(t == safe_tc or t.startswith(safe_tc + "-") for t in existing):
        return True
    res = subprocess.run(
        ["rustup", "toolchain", "install", safe_tc, "--profile", "minimal", "--component", ",".join(components)],
        env=env,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def ensure_rust_target_installed(
    toolchain: str,
    target: str,
    env: dict[str, str],
) -> tuple[bool, str | None]:
    """Ensure a rustup compilation target (e.g. wasm32-wasip1) is installed for toolchain."""
    safe_tc = validate_toolchain(toolchain)
    if not target or target.startswith("-") or not re.match(r"^[A-Za-z0-9._-]+$", target):
        raise ValueError(f"invalid rust target: {target!r}")

    rustc_bin = str(Path.home() / ".cargo" / "bin" / "rustc")
    if not Path(rustc_bin).is_file():
        rustc_bin = shutil.which("rustc", path=env.get("PATH")) or "rustc"

    sr = subprocess.run(
        [rustc_bin, f"+{safe_tc}", "--print", "sysroot"],
        env=env,
        capture_output=True,
        text=True,
    )
    if sr.returncode != 0 or not sr.stdout.strip():
        err = extract_error_snippet(sr.stderr or sr.stdout) or f"exit {sr.returncode}"
        return False, f"unable to resolve sysroot for toolchain {safe_tc}: {err}"

    sysroot = Path(sr.stdout.strip())
    rustlib_dir = sysroot / "lib" / "rustlib"
    target_dir = rustlib_dir / target
    if target_dir.is_dir():
        return True, None

    if rustlib_dir.exists() and not os.access(rustlib_dir, os.W_OK):
        return (
            False,
            f"target {target} is not installed for toolchain {safe_tc} and sysroot {rustlib_dir} is read-only",
        )

    rustup_bin = str(Path.home() / ".cargo" / "bin" / "rustup")
    if not Path(rustup_bin).is_file():
        rustup_bin = shutil.which("rustup", path=env.get("PATH")) or "rustup"

    add_res = subprocess.run(
        [rustup_bin, "target", "add", "--toolchain", safe_tc, target],
        env=env,
        capture_output=True,
        text=True,
    )
    if add_res.returncode != 0:
        err = extract_error_snippet(add_res.stderr or add_res.stdout) or f"exit {add_res.returncode}"
        return False, f"target {target} is not installed for toolchain {safe_tc} and `rustup target add` failed: {err}"
    return True, None


def _resolve_rustc_bin(env: dict[str, str]) -> str:
    rustc_bin = str(Path.home() / ".cargo" / "bin" / "rustc")
    if Path(rustc_bin).is_file():
        return rustc_bin
    return shutil.which("rustc", path=env.get("PATH")) or "rustc"


def probe_rustc_version(toolchain: str, env: dict[str, str]) -> str | None:
    """Return `rustc +<toolchain> --version` first line, or None if unavailable."""
    safe_tc = validate_toolchain(toolchain)
    rustc_bin = _resolve_rustc_bin(env)
    try:
        res = subprocess.run(
            [rustc_bin, f"+{safe_tc}", "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else None


def is_cranelift_available(toolchain: str, env: dict[str, str]) -> tuple[bool, str | None]:
    """Check whether rustc_codegen_cranelift is installed for the given toolchain."""
    safe_tc = validate_toolchain(toolchain)
    rustc_bin = _resolve_rustc_bin(env)
    try:
        sr = subprocess.run(
            [rustc_bin, f"+{safe_tc}", "--print", "sysroot"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"unable to probe rustc sysroot for toolchain {safe_tc}: {exc}"
    if sr.returncode == 0 and sr.stdout.strip():
        sysroot = Path(sr.stdout.strip())
        rustlib = sysroot / "lib" / "rustlib"
        if rustlib.is_dir():
            for cand in rustlib.glob("*/codegen-backends/*cranelift*"):
                if cand.is_file():
                    return True, None

    rustup_bin = str(Path.home() / ".cargo" / "bin" / "rustup")
    if not Path(rustup_bin).is_file():
        rustup_bin = shutil.which("rustup", path=env.get("PATH")) or "rustup"
    try:
        comp = subprocess.run(
            [rustup_bin, "component", "list", "--toolchain", safe_tc, "--installed"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if comp.returncode == 0:
            for line in comp.stdout.splitlines():
                if line.strip().startswith("rustc-codegen-cranelift"):
                    return True, None
    except (OSError, subprocess.TimeoutExpired):
        pass

    return False, f"rustc-codegen-cranelift-preview component is not installed for toolchain {safe_tc}"


def resolve_blaze_bin(blaze_bin: str | None, env: dict[str, str]) -> Path | None:
    """Resolve an explicit --blaze-bin path or fall back to PATH lookup."""
    if blaze_bin:
        p = Path(blaze_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
        return None
    found = shutil.which("blaze", path=env.get("PATH"))
    if found:
        p = Path(found)
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    return None


def probe_blaze_version(blaze_bin: Path, env: dict[str, str]) -> tuple[str | None, str | None]:
    """Run `blaze --version` and return (version_string, error_message)."""
    try:
        res = subprocess.run(
            [str(blaze_bin), "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"blaze --version failed: {exc}"
    if res.returncode != 0:
        snippet = extract_error_snippet((res.stderr or "") + "\n" + (res.stdout or ""))
        detail = f": {snippet}" if snippet else ""
        return None, f"blaze --version exited {res.returncode}{detail}"
    lines = [ln.strip() for ln in (res.stdout or res.stderr).splitlines() if ln.strip()]
    return (lines[0] if lines else "blaze (unknown version)"), None


def extract_blaze_unsafe_script_flags(output: str) -> list[str]:
    """Extract `--allow-unsafe-script=<pkg>` suggestions from Blaze error output."""
    cleaned = strip_ansi(output or "")
    seen: list[str] = []
    for pkg in BLAZE_UNSAFE_SCRIPT_RE.findall(cleaned):
        flag = f"--allow-unsafe-script={pkg}"
        if flag not in seen:
            seen.append(flag)
    return seen


def blaze_subprocess_env(base_env: dict[str, str], isolated_home: Path) -> dict[str, str]:
    """Build an isolated env for Blaze pointing HOME and BLAZE_HOME to isolated_home."""
    env = dict(base_env)
    if not env.get("CARGO_HOME"):
        env["CARGO_HOME"] = str(Path.home() / ".cargo")
    if not env.get("RUSTUP_HOME"):
        env["RUSTUP_HOME"] = str(Path.home() / ".rustup")
    env["HOME"] = str(isolated_home)
    env["BLAZE_HOME"] = str(isolated_home / ".blaze")
    return env


def _copy_blaze_bundled_toolchain(blaze_bin: Path, target_dot_blaze: Path) -> None:
    """Copy Blaze's bundled toolchain shelf (if shipped beside the binary) into .blaze."""
    candidates = [blaze_bin.parent / "toolchain"]
    resolved_parent = blaze_bin.resolve().parent
    if resolved_parent != blaze_bin.parent:
        candidates.append(resolved_parent / "toolchain")
    src_tc = next((c for c in candidates if c.is_dir()), None)
    if src_tc is None:
        return
    for dest in (target_dot_blaze / "toolchain", target_dot_blaze / "v2" / "toolchain"):
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_tc.iterdir():
            if item.is_file():
                dst_file = dest / item.name
                if not dst_file.exists():
                    shutil.copy2(item, dst_file)


def clone_blaze_isolated_home(seed_home: Path, dst_home: Path) -> Path:
    """Create a fresh isolated Blaze HOME from a pre-warmed seed home.

    Symlinks the large read-only toolchain/clang shelf and copies the pre-warmed
    stdlib store records so cold project builds start with a warm toolchain and
    zero cached project crates.
    """
    if dst_home.exists():
        cleanup_directory(dst_home)
    dst_dot = dst_home / ".blaze"
    dst_dot.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_home, 0o700)
    os.chmod(dst_dot, 0o700)

    seed_dot = seed_home / ".blaze"
    if not seed_dot.is_dir():
        return dst_home

    tc_src = seed_dot / "toolchain"
    if tc_src.exists():
        os.symlink(tc_src.resolve(), dst_dot / "toolchain")

    for sub in ("store", "warm-toolchain", "v2"):
        s_dir = seed_dot / sub
        if s_dir.is_dir():
            shutil.copytree(s_dir, dst_dot / sub, symlinks=True)

    env_secret = seed_dot / "env-secret"
    if env_secret.is_file():
        shutil.copy2(env_secret, dst_dot / "env-secret")

    return dst_home


def prepare_blaze_seed_home(
    blaze_bin: Path,
    work_dir: Path,
    base_env: dict[str, str],
) -> tuple[Path | None, str | None, str | None]:
    """Probe Blaze and prepare a pre-warmed seed HOME outside timed regions.

    Returns (seed_home, blaze_version, error_message).
    """
    version, v_err = probe_blaze_version(blaze_bin, base_env)
    if v_err is not None:
        return None, None, v_err

    seed_home = work_dir / "blaze-seed-home"
    seed_dot = seed_home / ".blaze"
    seed_dot.mkdir(parents=True, exist_ok=True)
    os.chmod(seed_home, 0o700)
    os.chmod(seed_dot, 0o700)

    # Check if caller pre-warmed a Blaze home (e.g. via BLAZE_HOME in CI).
    existing_dot: Path | None = None
    raw_blaze_home = base_env.get("BLAZE_HOME") or os.environ.get("BLAZE_HOME")
    probe_candidates: list[Path] = []
    if raw_blaze_home:
        p = Path(raw_blaze_home).expanduser()
        probe_candidates.extend([p, p / ".blaze"])
    probe_candidates.append(Path.home() / ".blaze")
    for cand in probe_candidates:
        if (cand / "warm-toolchain").is_dir() and (cand / "store").is_dir():
            existing_dot = cand
            break

    if existing_dot is not None:
        tc_src = existing_dot / "toolchain"
        if tc_src.exists():
            os.symlink(tc_src.resolve(), seed_dot / "toolchain")
        else:
            _copy_blaze_bundled_toolchain(blaze_bin, seed_dot)
        for sub in ("store", "warm-toolchain", "v2"):
            s_dir = existing_dot / sub
            if s_dir.is_dir():
                shutil.copytree(s_dir, seed_dot / sub, symlinks=True)
        env_secret = existing_dot / "env-secret"
        if env_secret.is_file():
            shutil.copy2(env_secret, seed_dot / "env-secret")
        return seed_home, version, None

    _copy_blaze_bundled_toolchain(blaze_bin, seed_dot)
    # Reuse any pre-downloaded clang shelf without re-downloading ~600 MB.
    for cand in probe_candidates:
        clang_dir = cand / "toolchain" / "clang"
        if clang_dir.is_dir() and not (seed_dot / "toolchain" / "clang").exists():
            (seed_dot / "toolchain").mkdir(parents=True, exist_ok=True)
            os.symlink(clang_dir.resolve(), seed_dot / "toolchain" / "clang")
            break

    warm_env = blaze_subprocess_env(base_env, seed_home)
    warm_res = run_timed([str(blaze_bin), "warm-toolchain"], env=warm_env, timeout=300)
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

    out_dir = out_dir.resolve()
    bin_dir = out_dir / "bin"
    backend_dir = out_dir / "backend"
    bin_dir.mkdir(parents=True, exist_ok=True)
    backend_dir.mkdir(parents=True, exist_ok=True)

    wt_dir = work_dir / f"wt-{sha[:12]}-{time.time_ns()}"
    created_wt = False
    src_dir = repo_root
    if safe_ref != "HEAD":
        git_run(repo_root, ["worktree", "add", "--detach", str(wt_dir), sha])
        created_wt = True
        src_dir = wt_dir

    try:
        if primary_toolchain:
            tc_primary = validate_toolchain(primary_toolchain)
        elif (src_dir / "rust-toolchain.toml").is_file():
            tc_primary = validate_toolchain(parse_rust_toolchain_toml(src_dir))
        elif fallback_toolchain:
            tc_primary = validate_toolchain(fallback_toolchain)
        else:
            tc_primary = validate_toolchain(parse_rust_toolchain_toml(repo_root))
        all_tcs: list[str] = [tc_primary]
        for extra in extra_toolchains or []:
            extra_clean = extra.strip()
            if extra_clean:
                tc_e = validate_toolchain(extra_clean)
                if tc_e not in all_tcs:
                    all_tcs.append(tc_e)

        target_root = work_dir / f"build-forge-{sha[:12]}"
        base_env = clean_base_env(
            {
                "CARGO_TARGET_DIR": str(target_root / "primary"),
                "CARGO_BUILD_BUILD_DIR": str(target_root / "primary-build"),
                "CARGO_INCREMENTAL": "0",
            }
        )
        cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
        if not Path(cargo_bin).is_file():
            cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

        # Build forge CLI + primary toolchain plugin.
        primary_env = dict(base_env)
        if not tc_primary.startswith("nightly"):
            primary_env["RUSTC_BOOTSTRAP"] = "1"
        ensure_toolchain_installed(tc_primary, primary_env)
        res = run_timed(
            [cargo_bin, f"+{tc_primary}", "build", "--release", "--locked", "-p", "forge-tool", "-p", "rustc_codegen_forge"],
            cwd=src_dir,
            env=primary_env,
        )
        if res["returncode"] != 0:
            raise RuntimeError(
                f"failed building forge ({safe_ref} / {tc_primary}): {extract_error_snippet(res['stderr'] or res['stdout'], 1200)}"
            )

        exe_name = "forge.exe" if "windows" in target else "forge"
        built_forge = target_root / "primary" / "release" / exe_name
        built_plugin = target_root / "primary" / "release" / plugin_name
        if not built_forge.is_file() or not built_plugin.is_file():
            raise RuntimeError(f"missing built artifacts in {target_root / 'primary' / 'release'}")

        dst_forge = bin_dir / exe_name
        shutil.copy2(built_forge, dst_forge)
        os.chmod(dst_forge, 0o755)

        plugins_map: dict[str, str] = {}
        tc_dir = backend_dir / tc_primary
        tc_dir.mkdir(parents=True, exist_ok=True)
        dst_plugin = tc_dir / plugin_name
        shutil.copy2(built_plugin, dst_plugin)
        os.chmod(dst_plugin, 0o644)
        plugins_map[tc_primary] = str(Path("backend") / tc_primary / plugin_name)

        # Build additional toolchain plugins (e.g. 1.101.0).
        for tc in all_tcs[1:]:
            extra_target = target_root / f"extra-{tc}"
            extra_env = clean_base_env(
                {
                    "CARGO_TARGET_DIR": str(extra_target),
                    "CARGO_BUILD_BUILD_DIR": str(target_root / f"extra-build-{tc}"),
                    "CARGO_INCREMENTAL": "0",
                }
            )
            if not tc.startswith("nightly"):
                extra_env["RUSTC_BOOTSTRAP"] = "1"
            ensure_toolchain_installed(tc, extra_env)
            r_extra = run_timed(
                [cargo_bin, f"+{tc}", "build", "--release", "--locked", "-p", "rustc_codegen_forge"],
                cwd=src_dir,
                env=extra_env,
            )
            if r_extra["returncode"] != 0:
                raise RuntimeError(
                    f"failed building plugin for {safe_ref} on toolchain {tc}: "
                    f"{extract_error_snippet(r_extra['stderr'] or r_extra['stdout'], 1200)}"
                )
            p_src = extra_target / "release" / plugin_name
            if not p_src.is_file():
                raise RuntimeError(f"missing built plugin {p_src}")
            p_dir = backend_dir / tc
            p_dir.mkdir(parents=True, exist_ok=True)
            p_dst = p_dir / plugin_name
            shutil.copy2(p_src, p_dst)
            os.chmod(p_dst, 0o644)
            plugins_map[tc] = str(Path("backend") / tc / plugin_name)

        # Resolve exact rustc version strings for manifest.
        tc_versions: dict[str, str] = {}
        rustc_bin = str(Path.home() / ".cargo" / "bin" / "rustc")
        if not Path(rustc_bin).is_file():
            rustc_bin = shutil.which("rustc", path=base_env["PATH"]) or "rustc"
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
    resolved_plugins: dict[str, Path] = {}
    for tc, rel in manifest.get("plugins", {}).items():
        p = bin_dir / rel
        if p.is_file():
            resolved_plugins[tc] = p
    return {
        "dir": bin_dir,
        "manifest": manifest,
        "forge_bin": forge_path,
        "plugins": resolved_plugins,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_stage2_bundle(bundle: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Fail before timing if any CLI or exact-toolchain backend is missing or changed."""
    m = bundle["manifest"]
    proof = m.get("stage2_pgo") or {}
    target = host_target_triple()
    tcs = m.get("toolchains") or []
    plugins = {tc: f"backend/{validate_toolchain(tc)}/{plugin_filename(target)}" for tc in tcs}
    if (
        m.get("target") != target or m.get("primary_toolchain") != required[0]
        or not set(required).issubset(plugins) or m.get("plugins") != plugins
        or m.get("forge_bin") != "bin/forge" or m.get("git_sha") != proof.get("sha")
        or not re.fullmatch(r"[a-f0-9]{40}", proof.get("sha", ""))
        or not proof.get("source")
        or not re.fullmatch(r"[a-f0-9]{64}", proof.get("archive_sha256") or proof.get("script_sha256", ""))
        or ("script_sha256" in proof and set(proof.get("pgo_matches", {})) != set(plugins))
    ):
        raise ValueError(f"invalid Stage 2 PGO manifest for {target}, expected {required}")
    paths = ["bin/forge", *plugins.values()]
    if proof.get("sha256") != {p: sha256_file(bundle["dir"] / p) for p in paths}:
        raise ValueError(f"Stage 2 PGO SHA-256 mismatch in {bundle['dir']}")
    return proof


def build_plugin_for_toolchain_on_demand(
    repo_root: Path,
    ref: str,
    toolchain: str,
    out_plugin: Path,
    work_dir: Path,
) -> Path | None:
    """Compile librustc_codegen_forge for an arbitrary toolchain on demand."""
    safe_ref = validate_git_ref(ref)
    safe_tc = validate_toolchain(toolchain)
    sha = resolve_git_sha(repo_root, safe_ref)
    target = host_target_triple()
    p_name = plugin_filename(target)

    wt_dir = work_dir / f"wt-plugin-{sha[:10]}-{time.time_ns()}"
    created_wt = False
    src_dir = repo_root
    if safe_ref != "HEAD":
        git_run(repo_root, ["worktree", "add", "--detach", str(wt_dir), sha])
        created_wt = True
        src_dir = wt_dir

    try:
        tdir = work_dir / f"plugin-build-{sha[:10]}-{safe_tc}"
        env = clean_base_env(
            {
                "CARGO_TARGET_DIR": str(tdir),
                "CARGO_BUILD_BUILD_DIR": str(tdir / "build"),
                "CARGO_INCREMENTAL": "0",
            }
        )
        if not safe_tc.startswith("nightly"):
            env["RUSTC_BOOTSTRAP"] = "1"
        if not ensure_toolchain_installed(safe_tc, env):
            return None
        cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
        if not Path(cargo_bin).is_file():
            cargo_bin = shutil.which("cargo", path=env["PATH"]) or "cargo"
        res = run_timed(
            [cargo_bin, f"+{safe_tc}", "build", "--release", "--locked", "-p", "rustc_codegen_forge"],
            cwd=src_dir,
            env=env,
        )
        if res["returncode"] != 0:
            return None
        built = tdir / "release" / p_name
        if not built.is_file():
            return None
        out_plugin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, out_plugin)
        os.chmod(out_plugin, 0o644)
        return out_plugin
    finally:
        if created_wt:
            git_run(repo_root, ["worktree", "remove", "--force", str(wt_dir)], check=False)
            if wt_dir.exists():
                cleanup_directory(wt_dir)


def resolve_plugin_for_tc(bundle: dict[str, Any], toolchain: str) -> Path | None:
    """Resolve the plugin for an exact toolchain match (no prefix matching)."""
    plugins: dict[str, Path] = bundle.get("plugins", {})
    if toolchain in plugins:
        return plugins[toolchain]
    return plugins.get("default")


# ---------------------------------------------------------------------------
# Statistical analysis & deterministic instruction count (Cachegrind Ir)
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile (Type 7) over a non-empty sorted list."""
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_samples(samples: list[float]) -> dict[str, Any] | None:
    """Return robust summary statistics (median, min, max, Q1, Q3, IQR, MAD) for samples."""
    clean = [float(x) for x in samples if x is not None and math.isfinite(float(x))]
    if not clean:
        return None
    s = sorted(clean)
    med = _percentile(s, 0.50)
    q1 = _percentile(s, 0.25)
    q3 = _percentile(s, 0.75)
    iqr = max(0.0, q3 - q1)
    mad = statistics.median([abs(x - med) for x in s])
    return {
        "n": len(s),
        "median_s": round(med, 6),
        "min_s": round(s[0], 6),
        "max_s": round(s[-1], 6),
        "q1_s": round(q1, 6),
        "q3_s": round(q3, 6),
        "iqr_s": round(iqr, 6),
        "mad_s": round(mad, 6),
        "samples_s": [round(x, 6) for x in clean],
    }


def _average_ranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Compute 1-indexed average ranks and tie group sizes."""
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    tie_sizes: list[int] = []
    i = 0
    n = len(indexed)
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
    n1 = len(xs)
    n2 = len(ys)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    combined = [float(x) for x in xs] + [float(y) for y in ys]
    ranks, tie_sizes = _average_ranks(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_min = min(u1, u2)
    n_tot = n1 + n2

    if not tie_sizes and n_tot <= 24:
        max_u = n1 * n2
        dp = [[0] * (max_u + 1) for _ in range(n1 + 1)]
        dp[0][0] = 1
        for pos in range(n_tot):
            k_hi = min(n1, pos + 1)
            for k in range(k_hi, 0, -1):
                shift = pos - (k - 1)
                if shift > max_u:
                    continue
                prev_row = dp[k - 1]
                cur_row = dp[k]
                for u in range(max_u - shift + 1):
                    cnt = prev_row[u]
                    if cnt:
                        cur_row[u + shift] += cnt
        tail = sum(dp[n1][: int(round(u_min)) + 1])
        total = math.comb(n_tot, n1)
        p_val = min(1.0, (2.0 * tail) / total)
        return float(u1), float(p_val)

    total_combos = math.comb(n_tot, n1)
    if total_combos <= 20000:
        mu_r1 = n1 * (n_tot + 1) / 2.0
        obs_dev = abs(r1 - mu_r1)
        extreme = 0
        for comb in itertools.combinations(ranks, n1):
            if abs(sum(comb) - mu_r1) >= obs_dev - 1e-12:
                extreme += 1
        return float(u1), min(1.0, extreme / total_combos)

    # Tie-corrected normal approximation with continuity correction.
    tie_term = sum(t * t * t - t for t in tie_sizes)
    denom = n_tot * (n_tot - 1)
    var = (n1 * n2 / 12.0) * ((n_tot + 1) - (tie_term / denom if denom > 0 else 0.0))
    if var <= 0.0:
        return float(u1), 1.0
    mu = n1 * n2 / 2.0
    z = max(0.0, abs(u1 - mu) - 0.5) / math.sqrt(var)
    p_val = math.erfc(z / math.sqrt(2.0))
    return float(u1), float(min(1.0, max(0.0, p_val)))


def wilcoxon_signed_rank_pvalue(diffs: list[float]) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test (exact DP incl. ties for m <= 20, normal approx otherwise)."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-15]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    abs_vals = [abs(d) for d in nz]
    ranks, tie_sizes = _average_ranks(abs_vals)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    total_rank = m * (m + 1) / 2.0
    w_min = min(w_plus, total_rank - w_plus)

    if m <= 20:
        # Average ranks are integer or half-integer, so 2 * rank is an exact integer.
        ranks2 = [int(round(2.0 * r)) for r in ranks]
        max_w2 = sum(ranks2)
        dp = [0] * (max_w2 + 1)
        dp[0] = 1
        for r2 in ranks2:
            for w2 in range(max_w2, r2 - 1, -1):
                dp[w2] += dp[w2 - r2]
        w_min2 = int(round(2.0 * w_min))
        tail = sum(dp[: w_min2 + 1])
        p_val = min(1.0, (2.0 * tail) / float(1 << m))
        return float(w_plus), float(p_val)

    tie_term = sum(t * t * t - t for t in tie_sizes)
    var = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_term) / 24.0
    if var <= 0.0:
        return float(w_plus), 1.0
    mu = total_rank / 2.0
    z = max(0.0, abs(w_plus - mu) - 0.5) / math.sqrt(var)
    p_val = math.erfc(z / math.sqrt(2.0))
    return float(w_plus), float(min(1.0, max(0.0, p_val)))


def compare_timing_samples(
    base_samples: list[float],
    head_samples: list[float],
    *,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
    alpha: float = DEFAULT_SIGNIFICANCE_ALPHA,
) -> dict[str, Any] | None:
    """Compare interleaved baseline vs head timing samples with statistical gating.

    A regression requires:
      1. Relative median increase > ``max_regression_pct``,
      2. Statistical significance (when n >= 3 samples per side): either unpaired
         Mann-Whitney U (p <= alpha) with separated IQRs / paired delta above threshold,
         OR paired Wilcoxon signed-rank on log-ratios (p <= alpha) with paired median
         delta above threshold (robust to shared-VM drift across rounds). When sample
         counts are too small for either test to achieve ``p <= alpha`` (e.g. ``n == 3``),
         falls back to strict separation: slower in every paired round AND non-overlapping
         min/max ranges (``min(head) > max(base)``).
      3. Absolute median increase >= effective noise floor: a tiny sub-millisecond
         timer-resolution floor (``min(abs_noise_floor_s, 0.25 ms)``) when multi-sample
         statistical significance is established, or the full ``abs_noise_floor_s``
         (default 2.0 ms) otherwise.
    """
    b_sum = summarize_samples(base_samples)
    h_sum = summarize_samples(head_samples)
    if not b_sum or not h_sum:
        return None
    b_clean = [float(x) for x in base_samples if x is not None and math.isfinite(float(x))]
    h_clean = [float(x) for x in head_samples if x is not None and math.isfinite(float(x))]

    b_med = float(statistics.median(b_clean))
    h_med = float(statistics.median(h_clean))
    delta_pct = pct_delta(h_med, b_med)
    abs_delta_s = h_med - b_med
    iqr_separated = h_sum["q1_s"] > b_sum["q3_s"]

    mwu_p: float | None = None
    wilcoxon_p: float | None = None
    paired_median_delta_pct: float | None = None
    min_paired_delta_pct: float | None = None
    slower_rounds = 0
    faster_rounds = 0
    total_pairs = 0

    if len(b_clean) >= 3 and len(h_clean) >= 3:
        _, mwu_p = mann_whitney_u_pvalue(b_clean, h_clean)
        if len(b_clean) == len(h_clean):
            total_pairs = len(b_clean)
            ratios = [h / b for b, h in zip(b_clean, h_clean) if b > 0.0 and h > 0.0]
            log_ratios = [math.log(r) for r in ratios]
            slower_rounds = sum(1 for b, h in zip(b_clean, h_clean) if h > b)
            faster_rounds = sum(1 for b, h in zip(b_clean, h_clean) if h < b)
            if ratios:
                paired_median_delta_pct = (statistics.median(ratios) - 1.0) * 100.0
                min_paired_delta_pct = (min(ratios) - 1.0) * 100.0
                _, wilcoxon_p = wilcoxon_signed_rank_pvalue(log_ratios)

    above_threshold = delta_pct is not None and delta_pct > max_regression_pct

    statistically_significant: bool | None = None
    if len(b_clean) >= 3 and len(h_clean) >= 3:
        paired_above = paired_median_delta_pct is not None and paired_median_delta_pct > max_regression_pct
        mwu_sig = mwu_p is not None and mwu_p <= alpha and (iqr_separated or paired_above or total_pairs == 0)
        wilcoxon_sig = wilcoxon_p is not None and wilcoxon_p <= alpha and paired_above
        min_mwu_p = min(1.0, 2.0 / float(math.comb(len(b_clean) + len(h_clean), len(b_clean))))
        min_wilcoxon_p = min(1.0, 2.0 / float(1 << total_pairs)) if total_pairs > 0 else 1.0
        if min_mwu_p > alpha and min_wilcoxon_p > alpha:
            strict_sep = (
                min(h_clean) > max(b_clean)
                and (total_pairs == 0 or slower_rounds == total_pairs)
            )
            statistically_significant = bool(strict_sep)
        else:
            statistically_significant = bool(mwu_sig or wilcoxon_sig)

    sig_floor_s = SIGNIFICANT_ABS_NOISE_FLOOR_MS / 1000.0
    effective_noise_floor_s = (
        min(abs_noise_floor_s, sig_floor_s) if statistically_significant is True else abs_noise_floor_s
    )
    above_noise_floor = abs_delta_s >= effective_noise_floor_s

    is_regression = bool(
        above_threshold
        and above_noise_floor
        and (statistically_significant is not False)
    )

    filter_reason: str | None = None
    if above_threshold and not is_regression:
        if statistically_significant is False:
            parts: list[str] = []
            if mwu_p is not None:
                parts.append(f"MWU p={mwu_p:.3f}")
            if wilcoxon_p is not None:
                parts.append(f"Wilcoxon p={wilcoxon_p:.3f}")
            if total_pairs:
                parts.append(f"slower {slower_rounds}/{total_pairs} rounds")
            if not iqr_separated:
                parts.append("overlapping IQR")
            filter_reason = "statistically insignificant (" + ", ".join(parts) + ")"
        elif not above_noise_floor:
            eff_ms = effective_noise_floor_s * 1000.0
            floor_lbl = f"{eff_ms:.1f}" if eff_ms >= 1.0 or eff_ms == 0.0 else f"{eff_ms:.2f}"
            filter_reason = (
                f"abs delta +{abs_delta_s * 1000:.2f} ms < {floor_lbl} ms noise floor"
            )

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
    """Return True when running on Linux x86-64 (target platform for Cachegrind Ir)."""
    return platform.system().lower() == "linux" and platform.machine().lower() in ("x86_64", "amd64")


def detect_cachegrind(
    env: dict[str, str],
    *,
    mode: str = "auto",
    timeout_s: int = DEFAULT_CACHEGRIND_TIMEOUT,
) -> dict[str, Any]:
    """Detect whether ``valgrind --tool=cachegrind`` is available and probe supported flags."""
    mode = validate_cachegrind_mode(mode)
    if mode == "off":
        return {
            "available": False,
            "mode": mode,
            "bin": None,
            "version": None,
            "cache_sim_disabled": False,
            "timeout_s": timeout_s,
            "reason": "disabled via --cachegrind=off",
        }
    if mode == "auto" and not is_linux_x86_64():
        return {
            "available": False,
            "mode": mode,
            "bin": None,
            "version": None,
            "cache_sim_disabled": False,
            "timeout_s": timeout_s,
            "reason": f"cachegrind auto-enabled on Linux x86-64 only (host={platform.system()}/{platform.machine()})",
        }

    vg_bin = shutil.which("valgrind", path=env.get("PATH"))
    if not vg_bin:
        return {
            "available": False,
            "mode": mode,
            "bin": None,
            "version": None,
            "cache_sim_disabled": False,
            "timeout_s": timeout_s,
            "reason": "valgrind not found on PATH",
        }

    version: str | None = None
    try:
        v_res = subprocess.run([vg_bin, "--version"], env=env, capture_output=True, text=True, timeout=10, check=False)
        if v_res.returncode == 0:
            version = (v_res.stdout or v_res.stderr or "").strip().splitlines()[0].strip() if (v_res.stdout or v_res.stderr or "").strip() else None
    except (OSError, subprocess.SubprocessError):
        version = None

    cache_sim_disabled = False
    try:
        h_res = subprocess.run(
            [vg_bin, "--tool=cachegrind", "--help"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        help_text = (h_res.stdout or "") + "\n" + (h_res.stderr or "")
        if h_res.returncode != 0 and "cachegrind" not in help_text.lower():
            return {
                "available": False,
                "mode": mode,
                "bin": vg_bin,
                "version": version,
                "cache_sim_disabled": False,
                "timeout_s": timeout_s,
                "reason": extract_error_snippet(help_text) or "valgrind cachegrind probe failed",
            }
        cache_sim_disabled = "--cache-sim" in help_text
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "mode": mode,
            "bin": vg_bin,
            "version": version,
            "cache_sim_disabled": False,
            "timeout_s": timeout_s,
            "reason": str(exc),
        }

    return {
        "available": True,
        "mode": mode,
        "bin": vg_bin,
        "version": version,
        "cache_sim_disabled": cache_sim_disabled,
        "timeout_s": max(1, int(timeout_s)),
        "reason": None,
    }


def parse_cachegrind_ir(out_text: str | None = None, stderr_text: str | None = None) -> int | None:
    """Parse exact executed instruction count (``Ir``) from Cachegrind output file or stderr."""
    if out_text:
        ir_idx: int | None = None
        summary_vals: list[str] | None = None
        for line in out_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("events:"):
                events = stripped[len("events:") :].strip().split()
                if "Ir" in events:
                    ir_idx = events.index("Ir")
            elif stripped.startswith("summary:"):
                vals = stripped[len("summary:") :].strip().split()
                if vals:
                    summary_vals = vals
        if summary_vals:
            idx = ir_idx if ir_idx is not None else 0
            if 0 <= idx < len(summary_vals):
                raw = summary_vals[idx].replace(",", "")
                if raw.isdigit():
                    return int(raw)

    if stderr_text:
        m = CACHEGRIND_I_REFS_RE.search(stderr_text)
        if m:
            raw = m.group(1).replace(",", "")
            if raw.isdigit():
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
    """Run ``valgrind --tool=cachegrind`` on one binary and return exact ``Ir`` count.

    Writes Cachegrind output to a dedicated temp file and unlinks it immediately in a
    ``finally`` block so no stray ``cachegrind.out.*`` files are ever left behind.
    """
    if not cachegrind_cfg or not cachegrind_cfg.get("available") or not cachegrind_cfg.get("bin"):
        return {"ir": None, "wall_s": None, "error": "cachegrind unavailable"}

    timeout_s = int(cachegrind_cfg.get("timeout_s") or DEFAULT_CACHEGRIND_TIMEOUT)
    fd, tmp_name = tempfile.mkstemp(prefix="forge-cg-", suffix=".out")
    os.close(fd)
    out_file = Path(tmp_name)
    try:
        cmd: list[str] = [str(cachegrind_cfg["bin"]), "--tool=cachegrind"]
        if cachegrind_cfg.get("cache_sim_disabled"):
            cmd.append("--cache-sim=no")
        cmd.extend(["--branch-sim=no", f"--cachegrind-out-file={out_file}", "--", str(binary_path), *args])
        res = run_timed(cmd, cwd=cwd, env=env, timeout=timeout_s)
        if res.get("timed_out"):
            return {
                "ir": None,
                "wall_s": round(res["wall_s"], 4),
                "error": f"cachegrind timeout after {timeout_s}s",
            }
        if res["returncode"] != 0:
            return {
                "ir": None,
                "wall_s": round(res["wall_s"], 4),
                "error": f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}",
            }
        out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.is_file() else ""
        ir_val = parse_cachegrind_ir(out_text, res.get("stderr"))
        if ir_val is None:
            return {
                "ir": None,
                "wall_s": round(res["wall_s"], 4),
                "error": "failed to parse Ir from cachegrind output",
            }
        return {"ir": ir_val, "wall_s": round(res["wall_s"], 4), "error": None}
    finally:
        try:
            out_file.unlink(missing_ok=True)
        except OSError:
            pass


def measure_cachegrind_ir_batch(
    tasks: list[tuple[Any, Path, list[str], Path | None, dict[str, str] | None]],
    cachegrind_cfg: dict[str, Any] | None,
    *,
    max_workers: int | None = None,
) -> dict[Any, dict[str, Any]]:
    """Measure Cachegrind ``Ir`` in parallel across CPU cores (``Ir`` is 100% deterministic)."""
    if not tasks or not cachegrind_cfg or not cachegrind_cfg.get("available"):
        return {}
    workers = max_workers or min(max(1, os.cpu_count() or 2), 4, len(tasks))
    results: dict[Any, dict[str, Any]] = {}
    if workers <= 1:
        for key, bin_path, args, cwd, env in tasks:
            try:
                results[key] = measure_cachegrind_ir(bin_path, args, cachegrind_cfg, cwd=cwd, env=env)
            except Exception as exc:
                results[key] = {"ir": None, "wall_s": None, "error": f"{type(exc).__name__}: {exc}"}
        return results

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(measure_cachegrind_ir, bin_path, args, cachegrind_cfg, cwd=cwd, env=env): key
            for key, bin_path, args, cwd, env in tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            try:
                results[key] = fut.result()
            except Exception as exc:
                results[key] = {"ir": None, "wall_s": None, "error": f"{type(exc).__name__}: {exc}"}
    return results


# ---------------------------------------------------------------------------
# Interleaved runtime measurement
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
    """Run binaries in rotating interleaved rounds to cancel VM noisy-neighbor & thermal drift.

    Collects both wall-clock and per-child CPU time (``utime + stime`` via ``wait4``)
    for every round, returning per-label distributions (median, min, IQR, MAD, raw samples),
    ``output_matches_cargo``, ``error``, and whether all core outputs are identical.
    Set ``check_stdout=False`` for commands whose stdout includes wall-clock timings
    when output determinism is verified separately.
    """
    labels = list(binaries.keys())
    wall_samples: dict[str, list[float]] = {k: [] for k in labels}
    cpu_samples: dict[str, list[float]] = {k: [] for k in labels}
    outputs: dict[str, str | None] = {k: None for k in labels}
    errors: dict[str, str | None] = {k: None for k in labels}

    # Optional untimed warmup rounds to warm page cache / CPU frequency before recording.
    for w in range(max(0, int(warmup))):
        order = labels[w % len(labels) :] + labels[: w % len(labels)] if labels else []
        for label in order:
            if errors[label] is not None:
                continue
            label_env = (per_label_env or {}).get(label, env)
            label_args = (per_label_args or {}).get(label, args)
            res = run_timed([str(binaries[label]), *label_args], cwd=cwd, env=label_env, timeout=timeout)
            if res["returncode"] != 0:
                errors[label] = f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"

    for r in range(runs):
        order = labels[r % len(labels) :] + labels[: r % len(labels)] if labels else []
        for label in order:
            if errors[label] is not None:
                continue
            label_env = (per_label_env or {}).get(label, env)
            label_args = (per_label_args or {}).get(label, args)
            res = run_timed([str(binaries[label]), *label_args], cwd=cwd, env=label_env, timeout=timeout)
            if res["returncode"] != 0:
                errors[label] = f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"
                continue
            wall_samples[label].append(res["wall_s"])
            cpu_val = res.get("cpu_s")
            if cpu_val is not None:
                cpu_samples[label].append(float(cpu_val))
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
        ws = wall_samples[label]
        cs = cpu_samples[label]
        w_sum = summarize_samples(ws)
        c_sum = summarize_samples(cs)
        if check_stdout:
            out_matches: bool | None = (
                (outputs[label] == ref_out) if (ref_out is not None and outputs[label] is not None) else False
            )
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
    return {
        "identical_stdout": all_identical,
        "runs": per_label,
    }


# ---------------------------------------------------------------------------
# Suite 1: programs (bench/programs/*.rs)
# ---------------------------------------------------------------------------


def _skipped_program_entry(reason: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "compiled": False,
        "compile_wall_s": None,
        "compile_cpu_s": None,
        "binary_size_bytes": None,
        "error": reason,
    }


def _skipped_cargo_entry(reason: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "cold_wall_s": None,
        "cold_cpu_s": None,
        "warm_wall_s": None,
        "warm_cpu_s": None,
        "noop_wall_s": None,
        "noop_cpu_s": None,
        "binary_size_bytes": None,
        "stripped_size_bytes": None,
        "fallbacks": 0,
        "whole_build_fallback": False,
        "fallback_details": {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None},
        "error": reason,
    }


def _attach_runtime_metrics(
    entry: dict[str, Any],
    run_info: dict[str, Any],
    *,
    prefix: str = "runtime_",
    include_match: bool = True,
) -> None:
    """Copy wall + CPU timing distributions from an ``interleaved_runtime`` label dict."""
    entry[f"{prefix}median_s"] = run_info.get("median_s")
    if run_info.get("min_s") is not None:
        entry[f"{prefix}min_s"] = run_info["min_s"]
    if run_info.get("iqr_s") is not None:
        entry[f"{prefix}iqr_s"] = run_info["iqr_s"]
    if run_info.get("mad_s") is not None:
        entry[f"{prefix}mad_s"] = run_info["mad_s"]
    if run_info.get("samples_s"):
        entry[f"{prefix}samples_s"] = run_info["samples_s"]
    if run_info.get("cpu_median_s") is not None:
        entry[f"{prefix}cpu_median_s"] = run_info["cpu_median_s"]
    if run_info.get("cpu_min_s") is not None:
        entry[f"{prefix}cpu_min_s"] = run_info["cpu_min_s"]
    if run_info.get("cpu_iqr_s") is not None:
        entry[f"{prefix}cpu_iqr_s"] = run_info["cpu_iqr_s"]
    if run_info.get("cpu_mad_s") is not None:
        entry[f"{prefix}cpu_mad_s"] = run_info["cpu_mad_s"]
    if run_info.get("cpu_samples_s"):
        entry[f"{prefix}cpu_samples_s"] = run_info["cpu_samples_s"]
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
    """Build wall + CPU paired comparison statistics for ``combined.json``."""
    if not base_entry or not head_entry:
        return None
    out: dict[str, Any] = {}
    bw = base_entry.get(f"{prefix}samples_s")
    hw = head_entry.get(f"{prefix}samples_s")
    if bw and hw:
        w_cmp = compare_timing_samples(
            bw,
            hw,
            max_regression_pct=max_regression_pct,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        if w_cmp:
            out["wall"] = w_cmp
    bc = base_entry.get(f"{prefix}cpu_samples_s")
    hc = head_entry.get(f"{prefix}cpu_samples_s")
    if bc and hc:
        c_cmp = compare_timing_samples(
            bc,
            hc,
            max_regression_pct=max_regression_pct,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        if c_cmp:
            out["cpu"] = c_cmp
    return out or None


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

    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
            "programs": [],
        }

    compare_list = [c for c in compare if c in ALL_COMPARE_COMPILERS]
    env = clean_base_env()
    rustc_bin = _resolve_rustc_bin(env)

    clif_ok = False
    clif_err: str | None = None
    if "cranelift" in compare_list:
        clif_ok, clif_err = is_cranelift_available(toolchain, env)

    out_dir = work_dir / "programs"
    out_dir.mkdir(parents=True, exist_ok=True)

    blaze_env: dict[str, str] | None = None
    blaze_skip_reason: str | None = blaze_error
    if "blaze" in compare_list:
        if blaze_bin is not None and blaze_seed_home is not None:
            prog_blaze_home = clone_blaze_isolated_home(blaze_seed_home, out_dir / "blaze-home")
            blaze_env = blaze_subprocess_env(env, prog_blaze_home)
        elif not blaze_skip_reason:
            blaze_skip_reason = "blaze binary unavailable"

    rows: list[dict[str, Any]] = []
    all_labels = ["cargo", "baseline", "head", *compare_list]
    cg_tasks: list[tuple[tuple[int, str], Path, list[str], Path | None, dict[str, str] | None]] = []
    cg_enabled = bool(cachegrind and cachegrind.get("available"))
    warmup_rounds = 1 if runtime_runs >= 3 else 0

    for src in sorted(programs_dir.glob("*.rs")):
        name = src.stem
        variants: list[tuple[str, Path | None]] = [
            ("cargo", None),
            ("baseline", base_plugin),
            ("head", head_plugin),
        ]
        compiled: dict[str, dict[str, Any]] = {}
        bins: dict[str, Path] = {}
        per_label_env: dict[str, dict[str, str]] = {}

        for label, plugin in variants:
            out_bin = out_dir / f"{name}.{label}"
            cmd = [rustc_bin, f"+{toolchain}", "-Copt-level=3", "-Cpanic=abort", "-Cdebuginfo=0"]
            if plugin is not None:
                cmd.append(f"-Zcodegen-backend={plugin}")
            cmd.extend([str(src), "-o", str(out_bin)])
            c_env = dict(env)
            if not toolchain.startswith("nightly") and plugin is not None:
                c_env["RUSTC_BOOTSTRAP"] = "1"
            res = run_timed(cmd, env=c_env, timeout=180)
            ok = res["returncode"] == 0 and out_bin.is_file()
            compiled[label] = {
                "compiled": ok,
                "compile_wall_s": round(res["wall_s"], 4),
                "compile_cpu_s": round(res["cpu_s"], 4),
                "binary_size_bytes": out_bin.stat().st_size if ok else None,
                "error": None if ok else extract_error_snippet(res["stderr"] or res["stdout"]),
            }
            if ok:
                bins[label] = out_bin

        if "cranelift" in compare_list:
            if not clif_ok:
                compiled["cranelift"] = _skipped_program_entry(clif_err or "cranelift unavailable")
            else:
                out_bin = out_dir / f"{name}.cranelift"
                cmd = [
                    rustc_bin,
                    f"+{toolchain}",
                    "-Zcodegen-backend=cranelift",
                    "-Copt-level=3",
                    "-Cpanic=abort",
                    "-Cdebuginfo=0",
                    str(src),
                    "-o",
                    str(out_bin),
                ]
                c_env = dict(env)
                if not toolchain.startswith("nightly"):
                    c_env["RUSTC_BOOTSTRAP"] = "1"
                res = run_timed(cmd, env=c_env, timeout=180)
                ok = res["returncode"] == 0 and out_bin.is_file()
                compiled["cranelift"] = {
                    "status": "ok" if ok else "failed",
                    "compiled": ok,
                    "compile_wall_s": round(res["wall_s"], 4),
                    "compile_cpu_s": round(res["cpu_s"], 4),
                    "binary_size_bytes": out_bin.stat().st_size if ok else None,
                    "error": None if ok else extract_error_snippet(res["stderr"] or res["stdout"]),
                }
                if ok:
                    bins["cranelift"] = out_bin

        if "blaze" in compare_list:
            if blaze_bin is None or blaze_env is None:
                compiled["blaze"] = _skipped_program_entry(blaze_skip_reason or "blaze unavailable")
            else:
                pkg_dir = out_dir / f"blaze-pkg-{name}"
                (pkg_dir / "src").mkdir(parents=True, exist_ok=True)
                pkg_name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
                if not pkg_name or pkg_name[0].isdigit():
                    pkg_name = f"p_{pkg_name}"
                (pkg_dir / "Cargo.toml").write_text(
                    f'[package]\nname = "{pkg_name}"\nversion = "0.1.0"\nedition = "2021"\n\n[workspace]\n',
                    encoding="utf-8",
                )
                shutil.copy2(src, pkg_dir / "src" / "main.rs")
                out_rel = f"{name}.blaze"
                out_bin = pkg_dir / out_rel
                cmd = [str(blaze_bin), "build", "--allow-unsafe", "-o", out_rel]
                res = run_timed(cmd, cwd=pkg_dir, env=blaze_env, timeout=180)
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
                bins,
                [],
                runs=runtime_runs,
                warmup=warmup_rounds,
                env=env,
                per_label_env=per_label_env or None,
                core_labels=("cargo", "baseline", "head") if compare_list else None,
            )
            if "cargo" in bins
            else None
        )
        status = "ok"
        if not all(compiled[k]["compiled"] for k in ("cargo", "baseline", "head")):
            status = "compile_failed"
        elif not rt_result or not rt_result["identical_stdout"]:
            status = "output_mismatch"

        row: dict[str, Any] = {
            "name": name,
            "status": status,
            "identical_stdout": bool(rt_result and rt_result["identical_stdout"]),
        }
        row_idx = len(rows)
        for label in all_labels:
            entry = dict(compiled[label])
            if rt_result and label in rt_result["runs"]:
                _attach_runtime_metrics(entry, rt_result["runs"][label], prefix="runtime_", include_match=True)
            else:
                entry["runtime_median_s"] = None
                entry["runtime_error"] = None
                entry["output_matches_cargo"] = False
            row[label] = entry
            if cg_enabled and label in ("cargo", "baseline", "head") and label in bins:
                cg_tasks.append(((row_idx, label), bins[label], [], None, env))
        pair_stats = _compute_pair_stats(
            row.get("baseline"),
            row.get("head"),
            prefix="runtime_",
            max_regression_pct=max_regression_pct,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        if pair_stats:
            row["runtime_stats"] = pair_stats
        rows.append(row)

    if cg_tasks and cg_enabled:
        cg_results = measure_cachegrind_ir_batch(cg_tasks, cachegrind)
        for (row_idx, label), cg_res in cg_results.items():
            entry = rows[row_idx][label]
            entry["cachegrind_ir"] = cg_res.get("ir")
            if cg_res.get("error"):
                entry["cachegrind_error"] = cg_res["error"]

    out_suite: dict[str, Any] = {
        "status": "ok",
        "toolchain": toolchain,
        "programs": rows,
    }
    if compare_list:
        out_suite["compare"] = compare_list
    return out_suite


# ---------------------------------------------------------------------------
# Suite 1.5: kernels (bench/kernels: 20 O3 crypto/hash/SIMD/inflate/auto-vec)
# ---------------------------------------------------------------------------


def parse_kernels_output(
    stdout_text: str,
    stderr_text: str,
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Parse ``bench/kernels`` stdout (``name\\tchecksum``) and stderr (``name\\titers\\tmin_ns\\tmed_ns``)."""
    checksums: dict[str, str] = {}
    for raw in (stdout_text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"malformed kernels stdout line: {line!r}")
        name, ck = parts[0].strip(), parts[1].strip()
        if not name or not ck:
            raise ValueError(f"empty kernels stdout field: {line!r}")
        checksums[name] = ck

    timings: dict[str, dict[str, int]] = {}
    for raw in (stderr_text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise ValueError(f"malformed kernels stderr line: {line!r}")
        name = parts[0].strip()
        iters, min_ns, med_ns = int(parts[1]), int(parts[2]), int(parts[3])
        if not name or iters <= 0 or min_ns < 0 or med_ns < 0:
            raise ValueError(f"invalid kernels timing values: {line!r}")
        timings[name] = {"iters": iters, "min_ns": min_ns, "med_ns": med_ns}

    return checksums, timings


def _geomean_ratios(ratios: list[float]) -> float | None:
    pos = [r for r in ratios if r is not None and r > 0.0 and math.isfinite(r)]
    if not pos:
        return None
    return round(math.exp(sum(math.log(r) for r in pos) / len(pos)), 4)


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

    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
            "kernels": [],
        }

    base_env = clean_base_env()
    if not ensure_toolchain_installed(toolchain, base_env):
        return {
            "status": "skipped",
            "reason": f"toolchain {toolchain} is not installed and could not be installed",
            "kernels": [],
        }

    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    suite_work = work_dir / "suite-kernels"
    suite_work.mkdir(parents=True, exist_ok=True)
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)

    runs = max(1, int(runtime_runs))
    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]

    try:
        fetch_copy = suite_work / "fetch-copy"
        copy_project_tree(src_dir, fetch_copy, ignore_names=(".git",), ignore_root_only=("target",))
        fetch_args = [cargo_bin, f"+{toolchain}", "fetch", "-q"]
        if (fetch_copy / "Cargo.lock").is_file():
            fetch_args.append("--locked")
        subprocess.run(fetch_args, cwd=fetch_copy, env=base_env, capture_output=True)
        shared_lock = fetch_copy / "Cargo.lock" if (fetch_copy / "Cargo.lock").is_file() else None

        build_results: dict[str, dict[str, Any]] = {}
        built_bins: dict[str, Path] = {}
        build_tail = ["build", "--release"]
        if shared_lock is not None:
            build_tail.append("--locked")

        for label, prefix_cmd, plugin in variants:
            proj_copy = suite_work / f"proj-{label}"
            copy_project_tree(src_dir, proj_copy, ignore_names=(".git",), ignore_root_only=("target",))
            if shared_lock and not (proj_copy / "Cargo.lock").is_file():
                shutil.copy2(shared_lock, proj_copy / "Cargo.lock")

            tdir = suite_work / f"target-{label}"
            bdir = suite_work / f"build-{label}"
            fhome = suite_work / f"forge-home-{label}"
            fstore = suite_work / f"forge-store-{label}"
            fhome.mkdir(parents=True, exist_ok=True)
            os.chmod(fhome, 0o700)

            v_env = dict(base_env)
            v_env["CARGO_TARGET_DIR"] = str(tdir)
            v_env["CARGO_BUILD_BUILD_DIR"] = str(bdir)
            v_env["FORGE_HOME"] = str(fhome)
            v_env["FORGE_STORE"] = str(fstore)
            if plugin is not None:
                v_env["FORGE_BACKEND"] = str(plugin)

            cmd = prefix_cmd + build_tail
            cold = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
            cold_fb = (
                parse_forge_fallbacks(cold["stderr"])
                if plugin is not None
                else {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None}
            )
            cold_whole_fb = bool(cold_fb.get("whole_build_fallback"))
            bin_path = find_release_binary(tdir, preferred_name="kernels")
            bin_exists = bool(bin_path and bin_path.is_file())
            cold_ok = cold["returncode"] == 0 and not cold_whole_fb and bin_exists
            cold_err: str | None = None
            if cold["returncode"] != 0:
                cold_err = extract_error_snippet(cold["stderr"] or cold["stdout"])
            elif cold_whole_fb:
                cold_err = (
                    f"whole-build LLVM fallback: "
                    f"{cold_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                )
            elif not bin_exists:
                cold_err = "expected release binary `kernels` not produced"

            entry: dict[str, Any] = {
                "status": "ok" if cold_ok else "failed",
                "compile_wall_s": round(cold["wall_s"], 4),
                "compile_cpu_s": round(cold["cpu_s"], 4),
                "binary_size_bytes": bin_path.stat().st_size if (cold_ok and bin_path) else None,
                "stripped_size_bytes": stripped_size_bytes(bin_path, strip_scratch) if (cold_ok and bin_path) else None,
                "fallbacks": int(cold_fb["count"]),
                "whole_build_fallback": cold_whole_fb,
                "fallback_details": cold_fb,
                "error": cold_err,
            }
            if cold_ok and bin_path is not None:
                built_bins[label] = bin_path
            build_results[label] = entry

        # Paired interleaved rounds rotating arm order each round.
        labels = [k for k in ("cargo", "baseline", "head") if k in built_bins]
        run_errors: dict[str, str | None] = {k: None for k in ("cargo", "baseline", "head")}
        first_stdout: dict[str, str | None] = {k: None for k in ("cargo", "baseline", "head")}
        checksums_by_label: dict[str, dict[str, str]] = {k: {} for k in ("cargo", "baseline", "head")}
        samples_by_label: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in ("cargo", "baseline", "head")}

        for r in range(runs):
            order = labels[r % len(labels) :] + labels[: r % len(labels)] if labels else []
            for label in order:
                if run_errors[label] is not None:
                    continue
                res = run_timed([str(built_bins[label])], env=base_env, timeout=timeout)
                if res["returncode"] != 0:
                    run_errors[label] = (
                        f"exit {res['returncode']}: {extract_error_snippet(res['stderr'] or res['stdout'])}"
                    )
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
                    first_stdout[label] = res["stdout"]
                    checksums_by_label[label] = ck_map
                elif first_stdout[label] != res["stdout"]:
                    run_errors[label] = "non-deterministic checksum output across rounds"
                    continue
                for kname, td in t_map.items():
                    kd = samples_by_label[label].setdefault(
                        kname,
                        {"iters": td["iters"], "samples_s": [], "min_samples_s": []},
                    )
                    kd["samples_s"].append(td["med_ns"] / 1e9)
                    kd["min_samples_s"].append(td["min_ns"] / 1e9)

        # Canonical kernel order (expected 20 first, plus any extras).
        ordered_names = list(KERNELS_EXPECTED_NAMES)
        for label in ("cargo", "baseline", "head"):
            for kname in samples_by_label[label]:
                if kname not in ordered_names:
                    ordered_names.append(kname)

        kernel_rows: list[dict[str, Any]] = []
        ratios_h_c: list[float] = []
        ratios_b_c: list[float] = []
        ratios_h_b: list[float] = []

        for kname in ordered_names:
            iters: int | None = None
            for label in ("cargo", "baseline", "head"):
                if kname in samples_by_label[label]:
                    iters = int(samples_by_label[label][kname]["iters"])
                    break

            ref_ck = checksums_by_label["cargo"].get(kname) if run_errors["cargo"] is None else None
            per_var: dict[str, dict[str, Any]] = {}
            for label in ("cargo", "baseline", "head"):
                kd = samples_by_label[label].get(kname)
                ss = kd["samples_s"] if kd else []
                ms = kd["min_samples_s"] if kd else []
                s_sum = summarize_samples(ss)
                ck = checksums_by_label[label].get(kname)
                v_err = run_errors[label]
                if v_err is None and build_results[label]["status"] != "ok":
                    v_err = build_results[label].get("error") or "build failed"
                ck_ok = bool(
                    v_err is None
                    and ref_ck is not None
                    and ck is not None
                    and ck == ref_ck
                )
                per_var[label] = {
                    "median_s": round(statistics.median(ss), 6) if ss else None,
                    "min_s": round(min(ms), 6) if ms else None,
                    "iqr_s": s_sum["iqr_s"] if s_sum else None,
                    "mad_s": s_sum["mad_s"] if s_sum else None,
                    "samples_s": [round(x, 6) for x in ss],
                    "checksum": ck,
                    "checksum_matches_cargo": ck_ok,
                    "error": v_err,
                }

            ck_identical = all(
                per_var[k]["error"] is None and per_var[k]["checksum_matches_cargo"]
                for k in ("cargo", "baseline", "head")
            )
            c_med = per_var["cargo"]["median_s"]
            b_med = per_var["baseline"]["median_s"]
            h_med = per_var["head"]["median_s"]

            h_over_c = round(h_med / c_med, 4) if (c_med and h_med and c_med > 0) else None
            b_over_c = round(b_med / c_med, 4) if (c_med and b_med and c_med > 0) else None
            h_over_b = round(h_med / b_med, 4) if (b_med and h_med and b_med > 0) else None
            if h_over_c is not None:
                ratios_h_c.append(h_over_c)
            if b_over_c is not None:
                ratios_b_c.append(b_over_c)
            if h_over_b is not None:
                ratios_h_b.append(h_over_b)

            row_status = "ok"
            if any(per_var[k]["error"] is not None for k in ("cargo", "baseline", "head")):
                row_status = "failed"
            elif not ck_identical:
                row_status = "checksum_mismatch"

            row: dict[str, Any] = {
                "name": kname,
                "iters": iters,
                "status": row_status,
                "checksum": ref_ck,
                "checksum_identical": ck_identical,
                "head_over_cargo": h_over_c,
                "baseline_over_cargo": b_over_c,
                "head_over_baseline": h_over_b,
                "cargo": per_var["cargo"],
                "baseline": per_var["baseline"],
                "head": per_var["head"],
            }
            if per_var["baseline"]["samples_s"] and per_var["head"]["samples_s"]:
                cmp = compare_timing_samples(
                    per_var["baseline"]["samples_s"],
                    per_var["head"]["samples_s"],
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=abs_noise_floor_s,
                )
                if cmp:
                    row["runtime_stats"] = {"wall": cmp}
            kernel_rows.append(row)

        ck_identical_count = sum(1 for r in kernel_rows if r["checksum_identical"])
        all_ck_identical = len(kernel_rows) == len(KERNELS_EXPECTED_NAMES) and ck_identical_count == len(kernel_rows)
        any_build_failed = any(build_results[k]["status"] != "ok" for k in ("cargo", "baseline", "head"))
        any_run_failed = any(run_errors[k] is not None for k in ("cargo", "baseline", "head"))
        any_forge_fallback = any(
            int(build_results[k].get("fallbacks", 0)) > 0 or bool(build_results[k].get("whole_build_fallback"))
            for k in ("baseline", "head")
        )

        overall_status = "ok"
        if any_build_failed or any_run_failed or any_forge_fallback:
            overall_status = "failed"
        elif not all_ck_identical:
            overall_status = "checksum_mismatch"

        return {
            "status": overall_status,
            "toolchain": toolchain,
            "runs": runs,
            "kernel_count": len(kernel_rows),
            "checksum_identical_count": ck_identical_count,
            "all_checksums_identical": all_ck_identical,
            "geomean_head_over_cargo": _geomean_ratios(ratios_h_c),
            "geomean_baseline_over_cargo": _geomean_ratios(ratios_b_c),
            "geomean_head_over_baseline": _geomean_ratios(ratios_h_b),
            "lt_1x_llvm_head": sum(1 for r in kernel_rows if r["head_over_cargo"] is not None and r["head_over_cargo"] < 1.0),
            "lt_1x_llvm_baseline": sum(
                1 for r in kernel_rows if r["baseline_over_cargo"] is not None and r["baseline_over_cargo"] < 1.0
            ),
            "build": build_results,
            "kernels": kernel_rows,
        }
    finally:
        cleanup_directory(suite_work)


# ---------------------------------------------------------------------------
# Suite 2 & 3: Cargo projects (synbench, realworld, laravel, freya, ripgrep, typst)
# ---------------------------------------------------------------------------


def copy_project_tree(
    src: Path,
    dst: Path,
    *,
    ignore_names: tuple[str, ...] = (".git",),
    ignore_root_only: tuple[str, ...] = ("target",),
) -> None:
    """Copy a project checkout preserving symlinks (including dangling test fixtures).

    ``ignore_root_only`` names (such as ``build`` or ``target``) are skipped only at the
    top level of ``src`` so nested source directories are preserved intact.
    """
    src_resolved = src.resolve()
    any_depth = set(ignore_names)
    root_only = set(ignore_root_only)

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored = {n for n in names if n in any_depth}
        if root_only and Path(dirpath).resolve() == src_resolved:
            ignored.update(n for n in names if n in root_only)
        return ignored

    shutil.copytree(src, dst, symlinks=True, ignore=_ignore)


def find_leaf_rs_file(project_dir: Path, preferred: Path | None = None) -> Path | None:
    if preferred and preferred.is_file() and not preferred.is_symlink():
        return preferred
    for candidate in (project_dir / "src" / "main.rs", project_dir / "src" / "lib.rs"):
        if candidate.is_file() and not candidate.is_symlink():
            return candidate
    rs_files = sorted(
        p
        for p in project_dir.rglob("*.rs")
        if "target" not in p.parts and ".git" not in p.parts and p.is_file() and not p.is_symlink()
    )
    return rs_files[0] if rs_files else None


def find_release_binary(target_dir: Path, preferred_name: str | None = None, example_name: str | None = None) -> Path | None:
    search_dir = target_dir / "release" / "examples" if example_name else target_dir / "release"
    if not search_dir.is_dir():
        return None
    if example_name:
        for cand in (search_dir / example_name, search_dir / f"{example_name}.exe"):
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    if preferred_name:
        for cand in (search_dir / preferred_name, search_dir / f"{preferred_name}.exe"):
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    # Fallback: largest executable file directly in search_dir.
    candidates: list[Path] = []
    for p in search_dir.iterdir():
        if p.is_file() and os.access(p, os.X_OK) and p.suffix not in (".d", ".rlib", ".rmeta", ".so", ".dylib", ".a"):
            candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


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
    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
        }

    compare_list = [c for c in compare if c in ALL_COMPARE_COMPILERS]
    suite_work = work_dir / f"suite-{suite_name}"
    suite_work.mkdir(parents=True, exist_ok=True)
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)

    base_env = clean_base_env(extra_env)
    if not ensure_toolchain_installed(toolchain, base_env):
        return {
            "status": "skipped",
            "reason": f"toolchain {toolchain} is not installed and could not be installed",
        }

    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    # Pre-fetch dependencies once into a staging copy so Cargo.lock & crate downloads are outside timed region.
    fetch_copy = suite_work / "fetch-copy"
    copy_project_tree(src_dir, fetch_copy, ignore_names=(".git",), ignore_root_only=("target",))
    subprocess.run([cargo_bin, f"+{toolchain}", "fetch", "-q"], cwd=fetch_copy, env=base_env, capture_output=True)
    shared_lock = fetch_copy / "Cargo.lock" if (fetch_copy / "Cargo.lock").is_file() else None

    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]

    results: dict[str, Any] = {}
    built_bins: dict[str, Path] = {}
    per_label_env: dict[str, dict[str, str]] = {}
    build_cmd_tail = ["build", "--release", *(build_extra_args or [])]

    for label, prefix_cmd, plugin in variants:
        proj_copy = suite_work / f"proj-{label}"
        copy_project_tree(src_dir, proj_copy, ignore_names=(".git",), ignore_root_only=("target",))
        if shared_lock and not (proj_copy / "Cargo.lock").is_file():
            shutil.copy2(shared_lock, proj_copy / "Cargo.lock")

        tdir = suite_work / f"target-{label}"
        bdir = suite_work / f"build-{label}"
        fhome = suite_work / f"forge-home-{label}"
        fstore = suite_work / f"forge-store-{label}"
        fhome.mkdir(parents=True, exist_ok=True)
        os.chmod(fhome, 0o700)

        v_env = dict(base_env)
        v_env["CARGO_TARGET_DIR"] = str(tdir)
        v_env["CARGO_BUILD_BUILD_DIR"] = str(bdir)
        v_env["FORGE_HOME"] = str(fhome)
        v_env["FORGE_STORE"] = str(fstore)
        if plugin is not None:
            v_env["FORGE_BACKEND"] = str(plugin)

        cmd = prefix_cmd + build_cmd_tail
        cold = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
        cold_fb = (
            parse_forge_fallbacks(cold["stderr"])
            if plugin is not None
            else {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None}
        )
        cold_whole_fb = bool(cold_fb.get("whole_build_fallback"))
        cold_ok = cold["returncode"] == 0 and not cold_whole_fb
        cold_err = None
        if cold["returncode"] != 0:
            cold_err = extract_error_snippet(cold["stderr"] or cold["stdout"])
        elif cold_whole_fb:
            cold_err = f"whole-build LLVM fallback: {cold_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"

        entry: dict[str, Any] = {
            "status": "ok" if cold_ok else "failed",
            "cold_wall_s": round(cold["wall_s"], 4),
            "cold_cpu_s": round(cold["cpu_s"], 4),
            "warm_wall_s": None,
            "warm_cpu_s": None,
            "noop_wall_s": None,
            "noop_cpu_s": None,
            "binary_size_bytes": None,
            "stripped_size_bytes": None,
            "fallbacks": cold_fb["count"],
            "whole_build_fallback": cold_whole_fb,
            "fallback_details": cold_fb,
            "error": cold_err,
        }

        if cold_ok:
            # Warm incremental rebuild: touch a leaf .rs file inside the temp copy.
            leaf = find_leaf_rs_file(proj_copy, (proj_copy / leaf_rel_path) if leaf_rel_path else None)
            if leaf is not None:
                orig_text = leaf.read_text(encoding="utf-8", errors="replace")
                leaf.write_text(orig_text + "\n// forge-bench warm touch\n", encoding="utf-8")
                warm = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
                warm_fb = parse_forge_fallbacks(warm["stderr"]) if plugin is not None else {"whole_build_fallback": False}
                if warm["returncode"] == 0 and not warm_fb.get("whole_build_fallback"):
                    entry["warm_wall_s"] = round(warm["wall_s"], 4)
                    entry["warm_cpu_s"] = round(warm["cpu_s"], 4)
                elif warm_fb.get("whole_build_fallback"):
                    entry["status"] = "failed"
                    entry["whole_build_fallback"] = True
                    entry["error"] = entry["error"] or f"warm rebuild whole-build LLVM fallback: {warm_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                else:
                    entry["status"] = "failed"
                    entry["error"] = entry["error"] or f"warm rebuild failed: {extract_error_snippet(warm['stderr'] or warm['stdout'])}"

            # No-op rebuild.
            noop = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
            noop_fb = parse_forge_fallbacks(noop["stderr"]) if plugin is not None else {"whole_build_fallback": False}
            if noop["returncode"] == 0 and not noop_fb.get("whole_build_fallback"):
                entry["noop_wall_s"] = round(noop["wall_s"], 4)
                entry["noop_cpu_s"] = round(noop["cpu_s"], 4)
            elif noop_fb.get("whole_build_fallback"):
                entry["status"] = "failed"
                entry["whole_build_fallback"] = True
                entry["error"] = entry["error"] or f"no-op rebuild whole-build LLVM fallback: {noop_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
            else:
                entry["status"] = "failed"
                entry["error"] = entry["error"] or f"no-op rebuild failed: {extract_error_snippet(noop['stderr'] or noop['stdout'])}"

            bin_path = find_release_binary(tdir, preferred_name=binary_name, example_name=example_name)
            if bin_path and bin_path.is_file():
                entry["binary_size_bytes"] = bin_path.stat().st_size
                entry["stripped_size_bytes"] = stripped_size_bytes(bin_path, strip_scratch)
                built_bins[label] = bin_path

        results[label] = entry

    # Optional comparison compiler: Cranelift (informational only).
    if "cranelift" in compare_list:
        clif_ok, clif_err = is_cranelift_available(toolchain, base_env)
        if not clif_ok:
            results["cranelift"] = _skipped_cargo_entry(clif_err or "cranelift unavailable")
        else:
            proj_copy = suite_work / "proj-cranelift"
            copy_project_tree(src_dir, proj_copy, ignore_names=(".git",), ignore_root_only=("target",))
            if shared_lock and not (proj_copy / "Cargo.lock").is_file():
                shutil.copy2(shared_lock, proj_copy / "Cargo.lock")

            tdir = suite_work / "target-cranelift"
            bdir = suite_work / "build-cranelift"
            c_env = dict(base_env)
            c_env["CARGO_TARGET_DIR"] = str(tdir)
            c_env["CARGO_BUILD_BUILD_DIR"] = str(bdir)
            c_env["CARGO_PROFILE_RELEASE_CODEGEN_BACKEND"] = "cranelift"
            if not toolchain.startswith("nightly"):
                c_env["RUSTC_BOOTSTRAP"] = "1"

            cmd = [cargo_bin, f"+{toolchain}", "build", "--release", "-Zcodegen-backend", *(build_extra_args or [])]
            cold = run_timed(cmd, cwd=proj_copy, env=c_env, timeout=timeout)
            cold_ok = cold["returncode"] == 0
            c_entry: dict[str, Any] = {
                "status": "ok" if cold_ok else "failed",
                "cold_wall_s": round(cold["wall_s"], 4),
                "cold_cpu_s": round(cold["cpu_s"], 4),
                "warm_wall_s": None,
                "warm_cpu_s": None,
                "noop_wall_s": None,
                "noop_cpu_s": None,
                "binary_size_bytes": None,
                "stripped_size_bytes": None,
                "fallbacks": 0,
                "whole_build_fallback": False,
                "fallback_details": {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None},
                "error": None if cold_ok else extract_error_snippet(cold["stderr"] or cold["stdout"]),
            }
            if cold_ok:
                leaf = find_leaf_rs_file(proj_copy, (proj_copy / leaf_rel_path) if leaf_rel_path else None)
                if leaf is not None:
                    orig_text = leaf.read_text(encoding="utf-8", errors="replace")
                    leaf.write_text(orig_text + "\n// forge-bench warm touch\n", encoding="utf-8")
                    warm = run_timed(cmd, cwd=proj_copy, env=c_env, timeout=timeout)
                    if warm["returncode"] == 0:
                        c_entry["warm_wall_s"] = round(warm["wall_s"], 4)
                        c_entry["warm_cpu_s"] = round(warm["cpu_s"], 4)
                    else:
                        c_entry["status"] = "failed"
                        c_entry["error"] = (
                            c_entry["error"]
                            or f"warm rebuild failed: {extract_error_snippet(warm['stderr'] or warm['stdout'])}"
                        )

                noop = run_timed(cmd, cwd=proj_copy, env=c_env, timeout=timeout)
                if noop["returncode"] == 0:
                    c_entry["noop_wall_s"] = round(noop["wall_s"], 4)
                    c_entry["noop_cpu_s"] = round(noop["cpu_s"], 4)
                else:
                    c_entry["status"] = "failed"
                    c_entry["error"] = (
                        c_entry["error"]
                        or f"noop rebuild failed: {extract_error_snippet(noop['stderr'] or noop['stdout'])}"
                    )

                bin_path = find_release_binary(tdir, preferred_name=binary_name, example_name=example_name)
                if bin_path and bin_path.is_file():
                    c_entry["binary_size_bytes"] = bin_path.stat().st_size
                    c_entry["stripped_size_bytes"] = stripped_size_bytes(bin_path, strip_scratch)
                    built_bins["cranelift"] = bin_path
            results["cranelift"] = c_entry

    # Optional comparison compiler: Blaze (informational only).
    if "blaze" in compare_list:
        if blaze_bin is None or blaze_seed_home is None:
            results["blaze"] = _skipped_cargo_entry(blaze_error or "blaze binary unavailable")
        elif example_name:
            results["blaze"] = _skipped_cargo_entry(f"blaze build does not support --example {example_name}")
        else:
            proj_copy = suite_work / "proj-blaze"
            copy_project_tree(src_dir, proj_copy, ignore_names=(".git",), ignore_root_only=("target",))
            if shared_lock and not (proj_copy / "Cargo.lock").is_file():
                shutil.copy2(shared_lock, proj_copy / "Cargo.lock")

            b_home = clone_blaze_isolated_home(blaze_seed_home, suite_work / "blaze-home")
            b_env = blaze_subprocess_env(base_env, b_home)
            out_rel = f"{binary_name or suite_name}.blaze"
            out_bin = proj_copy / out_rel
            cmd = [str(blaze_bin), "build", "--allow-unsafe", "-o", out_rel]

            cold = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)
            if cold["returncode"] != 0:
                extra_unsafe = extract_blaze_unsafe_script_flags(
                    (cold["stderr"] or "") + "\n" + (cold["stdout"] or "")
                )
                if extra_unsafe:
                    # Reset project .blaze state and isolated home so retry measures a true cold build.
                    cleanup_directory(proj_copy / ".blaze")
                    out_bin.unlink(missing_ok=True)
                    b_home = clone_blaze_isolated_home(blaze_seed_home, suite_work / "blaze-home")
                    b_env = blaze_subprocess_env(base_env, b_home)
                    cmd = [*cmd, *extra_unsafe]
                    cold = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)

            cold_ok = cold["returncode"] == 0 and out_bin.is_file()
            b_entry: dict[str, Any] = {
                "status": "ok" if cold_ok else "failed",
                "cold_wall_s": round(cold["wall_s"], 4),
                "cold_cpu_s": round(cold["cpu_s"], 4),
                "warm_wall_s": None,
                "warm_cpu_s": None,
                "noop_wall_s": None,
                "noop_cpu_s": None,
                "binary_size_bytes": None,
                "stripped_size_bytes": None,
                "fallbacks": 0,
                "whole_build_fallback": False,
                "fallback_details": {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None},
                "error": None
                if cold_ok
                else extract_error_snippet((cold["stderr"] or "") + "\n" + (cold["stdout"] or "")),
            }
            if cold_ok:
                leaf = find_leaf_rs_file(proj_copy, (proj_copy / leaf_rel_path) if leaf_rel_path else None)
                if leaf is not None:
                    orig_text = leaf.read_text(encoding="utf-8", errors="replace")
                    leaf.write_text(orig_text + "\n// forge-bench warm touch\n", encoding="utf-8")
                    warm = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)
                    if warm["returncode"] == 0:
                        b_entry["warm_wall_s"] = round(warm["wall_s"], 4)
                        b_entry["warm_cpu_s"] = round(warm["cpu_s"], 4)
                    else:
                        b_entry["status"] = "failed"
                        b_entry["error"] = b_entry["error"] or (
                            f"warm rebuild failed: "
                            f"{extract_error_snippet((warm['stderr'] or '') + chr(10) + (warm['stdout'] or ''))}"
                        )

                noop = run_timed(cmd, cwd=proj_copy, env=b_env, timeout=timeout)
                if noop["returncode"] == 0:
                    b_entry["noop_wall_s"] = round(noop["wall_s"], 4)
                    b_entry["noop_cpu_s"] = round(noop["cpu_s"], 4)
                else:
                    b_entry["status"] = "failed"
                    b_entry["error"] = b_entry["error"] or (
                        f"noop rebuild failed: "
                        f"{extract_error_snippet((noop['stderr'] or '') + chr(10) + (noop['stdout'] or ''))}"
                    )

                if out_bin.is_file():
                    b_entry["binary_size_bytes"] = out_bin.stat().st_size
                    b_entry["stripped_size_bytes"] = stripped_size_bytes(out_bin, strip_scratch)
                    built_bins["blaze"] = out_bin
                    per_label_env["blaze"] = b_env
            results["blaze"] = b_entry

    runtime_info = None
    pair_stats = None
    if run_binary and "cargo" in built_bins:
        warmup_rounds = 1 if runtime_runs >= 3 else 0
        runtime_info = interleaved_runtime(
            built_bins,
            run_args or [],
            runs=runtime_runs,
            warmup=warmup_rounds,
            env=base_env,
            per_label_env=per_label_env or None,
            core_labels=("cargo", "baseline", "head") if compare_list else None,
        )
        for label in ("cargo", "baseline", "head", *compare_list):
            if label in results and label in runtime_info["runs"]:
                _attach_runtime_metrics(results[label], runtime_info["runs"][label], prefix="runtime_", include_match=True)
        pair_stats = _compute_pair_stats(
            results.get("baseline"),
            results.get("head"),
            prefix="runtime_",
            max_regression_pct=max_regression_pct,
            abs_noise_floor_s=abs_noise_floor_s,
        )

        if cachegrind and cachegrind.get("available"):
            cg_tasks = [
                (label, built_bins[label], list(run_args or []), None, base_env)
                for label in ("cargo", "baseline", "head")
                if label in built_bins
            ]
            cg_results = measure_cachegrind_ir_batch(cg_tasks, cachegrind)
            for label, cg_res in cg_results.items():
                results[label]["cachegrind_ir"] = cg_res.get("ir")
                if cg_res.get("error"):
                    results[label]["cachegrind_error"] = cg_res["error"]

    overall_status = "ok"
    if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")):
        overall_status = "failed"
    elif runtime_info and not runtime_info["identical_stdout"]:
        overall_status = "output_mismatch"

    out: dict[str, Any] = {
        "status": overall_status,
        "toolchain": toolchain,
        "identical_stdout": runtime_info["identical_stdout"] if runtime_info else None,
        "cargo": results["cargo"],
        "baseline": results["baseline"],
        "head": results["head"],
    }
    if suite_name == "laravel-rust" and overall_status == "ok":
        if __package__:
            from .laravel_rust import benchmark
        else:
            from laravel_rust import benchmark

        try:
            out["http"] = benchmark(built_bins, suite_work, runtime_runs)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            out["status"] = "failed"
            out["http"] = {"status": "failed", "reason": str(exc)}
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
            lines = [
                ln
                for ln in rs.read_text(encoding="utf-8", errors="replace").splitlines(True)
                if not ln.lstrip().startswith(("//!", "#!["))
            ]
            chunk = "".join(lines)
            parts.append(chunk)
            total_len += len(chunk)
            if total_len >= 512 * 1024:
                break
        if parts:
            out_file.write_text("\n".join(parts), encoding="utf-8")
            return out_file
    staged = repo_root / "bench" / "compile" / "synbench" / "synbench-input.rs"
    if staged.is_file():
        shutil.copy2(staged, out_file)
        return out_file
    fallback = repo_root / "bench" / "compile" / "synbench" / "src" / "main.rs"
    shutil.copy2(fallback, out_file)
    return out_file


def prepare_ripgrep_fixture(work_dir: Path) -> Path:
    """Create a deterministic multi-file text corpus for ripgrep CLI benchmarking."""
    fixture_dir = work_dir / "ripgrep-fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    words = (
        "alpha",
        "beta",
        "gamma",
        "delta",
        "kernel",
        "vector",
        "codegen",
        "module",
        "scalar",
        "stream",
        "buffer",
        "search",
    )
    state = 0x1234_5678_9ABC_DEF1
    for shard_idx in range(16):
        lines: list[str] = []
        for line_idx in range(2500):
            state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            w0 = words[(state >> 16) % len(words)]
            w1 = words[(state >> 24) % len(words)]
            w2 = words[(state >> 32) % len(words)]
            num = (state >> 40) % 10000
            if (line_idx + shard_idx) % 23 == 0:
                lines.append(
                    f"line={line_idx:04d} shard={shard_idx:02d} tag=forge_{w0}_{num:04d} payload={w1}_{w2}"
                )
            else:
                lines.append(
                    f"line={line_idx:04d} shard={shard_idx:02d} item={w0}_{w1}_{w2} count={num:04d}"
                )
        block = "\n".join(lines) + "\n"
        (fixture_dir / f"shard_{shard_idx:02d}.txt").write_text(block * 24, encoding="utf-8")
    return fixture_dir


def prepare_typst_fixture(work_dir: Path) -> Path:
    """Create a deterministic single-page Typst document for SVG compile benchmarking."""
    fixture_dir = work_dir / "typst-fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    doc = fixture_dir / "bench-doc.typ"
    doc.write_text(
        """#set page(height: auto, width: 210mm, margin: 15mm)
#set text(size: 10pt)

= Forge Typst Benchmark Document

This deterministic document exercises Typst parsing, scripting, math layout, tables, and SVG rendering
using only embedded fonts.

== Series & Equations

$ sum_(k=1)^n 1 / k^2 = pi^2 / 6, quad integral_0^1 x^m (1 - x)^n d x = (m! n!) / (m + n + 1)! $

== Generated Summary Table

#let rows = range(1, 61).map(i => (
  [#i],
  [kernel-#i],
  [#calc.rem(i * 37 + 11, 997)],
  [#calc.round(i * 1.6180339, digits: 3)],
))

#table(
  columns: (auto, 1fr, auto, auto),
  [*Idx*], [*Kernel*], [*Hash*], [*Ratio*],
  ..rows.flatten(),
)

== Structured Sections

#for s in range(1, 13) [
  === Section #s
  Deterministic paragraph #s verifying layout stability across `cargo` (LLVM) and Forge codegen.
  - Item #s.1: value = #(s * s + 3 * s + 7)
  - Item #s.2: checksum = #(calc.rem(s * 7919, 65521))
]
""",
        encoding="utf-8",
    )
    return doc


def clone_or_use_repo(
    repo_url: str,
    local_dir: str | None,
    dest_dir: Path,
    *,
    ref: str | None = None,
    recurse_submodules: bool = False,
) -> tuple[Path | None, str | None]:
    if local_dir:
        p = Path(local_dir).resolve()
        if not p.is_dir():
            return None, f"provided directory does not exist: {p}"
        return p, None
    if ref:
        safe_ref = validate_git_ref(ref)
        dest_dir.mkdir(parents=True, exist_ok=True)
        cmds: list[list[str]] = [
            ["git", "init", "-q"],
            ["git", "remote", "add", "origin", repo_url],
            ["git", "fetch", "--depth", "1", "origin", "--", safe_ref],
            ["git", "checkout", "-q", "FETCH_HEAD"],
        ]
        for cmd in cmds:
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
    clone_cmd = ["git", "clone", "--depth", "1"]
    if recurse_submodules:
        clone_cmd.extend(["--recurse-submodules", "--shallow-submodules"])
    clone_cmd.extend([repo_url, str(dest_dir)])
    res = run_timed(clone_cmd, timeout=300)
    if res["returncode"] != 0:
        return None, f"git clone {repo_url} failed: {extract_error_snippet(res['stderr'] or res['stdout'])}"
    return dest_dir, None


def prepare_skia_env(work_dir: Path, skia_tarball: str | None) -> dict[str, str]:
    """Return env dict with SKIA_BINARIES_URL=file://... when a local Skia tarball is available."""
    env: dict[str, str] = {"CI": "true"}
    if skia_tarball:
        p = Path(skia_tarball).resolve()
        if p.is_file():
            env["SKIA_BINARIES_URL"] = p.as_uri()
            return env
    existing = os.environ.get("SKIA_BINARIES_URL", "").strip()
    if existing:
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


def make_shopify_cart(n: int) -> str:
    """Deterministic Shopify-shaped function input with n cart lines.

    Matches benchmarks/shopify-function/run.py byte-for-byte.
    """
    rng = random.Random(n)
    lines = []
    for i in range(n):
        pid = 1000 + i
        lines.append(
            {
                "id": f"gid://shopify/CartLine/{i + 1}",
                "quantity": rng.choice([1, 1, 2, 3, 5, 7, 10, 12, 25, 30]),
                "cost": {
                    "amountPerQuantity": {
                        "amount": f"{rng.randint(99, 49999) / 100:.2f}",
                        "currencyCode": "USD",
                    }
                },
                "merchandise": {
                    "__typename": "ProductVariant",
                    "id": f"gid://shopify/ProductVariant/{pid}",
                    "product": {
                        "id": f"gid://shopify/Product/{pid}",
                        "vendor": rng.choice(SHOPIFY_VENDORS),
                        "tags": rng.sample(SHOPIFY_TAGS, rng.randint(0, 3)),
                    },
                },
            }
        )
    return json.dumps(
        {
            "cart": {
                "lines": lines,
                "buyerIdentity": {
                    "customer": {
                        "hasTags": [
                            {"tag": "vip", "hasTag": n % 2 == 1},
                            {"tag": "wholesale", "hasTag": False},
                        ]
                    }
                },
            },
            "discount": {"metafield": {"value": json.dumps(SHOPIFY_CONFIG)}},
        }
    )


def measure_wasm_code_stats(wasm_path: Path, env: dict[str, str] | None = None) -> dict[str, int | None] | None:
    """Return {code_bytes, static_instrs, locals} via wasm-tools if available, else None."""
    if not wasm_path.is_file():
        return None
    wt_bin = shutil.which("wasm-tools", path=(env or {}).get("PATH"))
    if not wt_bin:
        return None
    obj = subprocess.run(
        [wt_bin, "objdump", str(wasm_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if obj.returncode != 0:
        return None
    m = re.search(r"code\s*\|\s*0x[0-9a-f]+\s*-\s*0x[0-9a-f]+\s*\|\s*(\d+) bytes", obj.stdout)
    code_bytes = int(m.group(1)) if m else None

    dis = subprocess.run(
        [wt_bin, "print", str(wasm_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if dis.returncode != 0:
        return {"code_bytes": code_bytes, "static_instrs": None, "locals": None}

    instrs = 0
    locals_ = 0
    in_func = False
    for line in dis.stdout.splitlines():
        s = line.strip()
        if s.startswith("(func "):
            in_func = True
            continue
        if not in_func or not s:
            continue
        if s.startswith("(local "):
            locals_ += len(re.findall(r"\b[if](32|64)\b|\bv128\b|\b\w+ref\b", s))
        elif s.startswith("(") and not s.startswith("(;"):
            in_func = False
        elif s != ")" and not s.startswith(";;"):
            instrs += 1
    return {"code_bytes": code_bytes, "static_instrs": instrs, "locals": locals_}


class ShopifyWasmRunner:
    """Runs a WASI wasm module with stdin JSON, returning (stdout_bytes, executed_instructions_or_None).

    Priority:
      1. Shopify `function-runner` on PATH (exact Shopify instruction count)
      2. Python `wasmtime` module with fuel metering (exact executed instruction count)
      3. `wasmtime` CLI on PATH (stdout verification only, no instruction count)
    """

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self.env = env
        path = (env or {}).get("PATH")
        self.fr = shutil.which("function-runner", path=path)
        self.wt = shutil.which("wasmtime", path=path)
        try:
            import wasmtime  # type: ignore[import-not-found]  # noqa: F401

            self.py = True
        except ImportError:
            self.py = False

        if self.fr:
            self.mode: str | None = "function-runner"
            self.name: str | None = "function-runner"
        elif self.py:
            self.mode = "python-wasmtime"
            self.name = "python-wasmtime"
        elif self.wt:
            self.mode = "wasmtime-cli"
            self.name = "wasmtime (no fuel)"
        else:
            self.mode = None
            self.name = None

    @property
    def available(self) -> bool:
        return self.mode is not None

    def run(self, wasm_path: Path, payload: str, *, timeout: int = 120) -> tuple[bytes, int | None]:
        if self.mode == "function-runner":
            assert self.fr is not None
            proc = subprocess.run(
                [self.fr, "-f", str(wasm_path), "--json"],
                input=payload,
                env=self.env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"function-runner exit {proc.returncode}: {extract_error_snippet(proc.stderr or proc.stdout)}"
                )
            parsed = json.loads(proc.stdout)
            if "output" not in parsed:
                raise RuntimeError(
                    f"function-runner JSON missing 'output': {extract_error_snippet(proc.stderr or proc.stdout)}"
                )
            out_bytes = json.dumps(parsed["output"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            instr = parsed.get("instructions")
            return out_bytes, int(instr) if instr is not None else None

        if self.mode == "python-wasmtime":
            return self._run_py_wasmtime(wasm_path, payload)

        if self.mode == "wasmtime-cli":
            assert self.wt is not None
            proc_b = subprocess.run(
                [self.wt, "run", str(wasm_path)],
                input=payload.encode("utf-8"),
                env=self.env,
                capture_output=True,
                timeout=timeout,
            )
            if proc_b.returncode != 0:
                err_txt = (proc_b.stderr or proc_b.stdout).decode("utf-8", errors="replace")
                raise RuntimeError(f"wasmtime exit {proc_b.returncode}: {extract_error_snippet(err_txt)}")
            raw = proc_b.stdout
            json.loads(raw.decode("utf-8"))
            return raw, None

        raise RuntimeError("no wasm runner available (install function-runner, `pip install wasmtime`, or wasmtime CLI)")

    def _run_py_wasmtime(self, wasm_path: Path, payload: str) -> tuple[bytes, int]:
        import wasmtime as w  # type: ignore[import-not-found]

        cfg = w.Config()
        cfg.consume_fuel = True
        eng = w.Engine(cfg)
        store = w.Store(eng)
        start_fuel = 1 << 62
        store.set_fuel(start_fuel)
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / "in"
            out = Path(d) / "out"
            inp.write_text(payload, encoding="utf-8")
            wasi = w.WasiConfig()
            wasi.stdin_file = str(inp)
            wasi.stdout_file = str(out)
            store.set_wasi(wasi)
            linker = w.Linker(eng)
            linker.define_wasi()
            inst = linker.instantiate(store, w.Module.from_file(eng, str(wasm_path)))
            try:
                inst.exports(store)["_start"](store)
            except w.ExitTrap as e:
                if e.code != 0:
                    raise RuntimeError(f"wasm exited with code {e.code}") from e
            raw = out.read_bytes()
            json.loads(raw.decode("utf-8"))
            return raw, int(start_fuel - store.get_fuel())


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

    selected_profiles = (
        validate_shopify_profiles(",".join(profiles)) if profiles is not None else list(DEFAULT_SHOPIFY_PROFILES)
    )

    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
            "profiles": [],
        }

    base_env = clean_base_env()
    for var in ("FORGE_BUILD_STD", "CARGO_PROFILE_RELEASE_OPT_LEVEL", "CARGO_PROFILE_RELEASE_LTO"):
        base_env.pop(var, None)

    if not ensure_toolchain_installed(toolchain, base_env):
        return {
            "status": "skipped",
            "reason": f"toolchain {toolchain} is not installed and could not be installed",
            "profiles": [],
        }

    target_ok, target_err = ensure_rust_target_installed(toolchain, SHOPIFY_TARGET, base_env)
    if not target_ok:
        return {
            "status": "skipped",
            "reason": target_err or f"missing {SHOPIFY_TARGET} target for toolchain {toolchain}",
            "profiles": [],
        }

    runner = ShopifyWasmRunner(base_env)
    if not runner.available:
        return {
            "status": "skipped",
            "reason": "no wasm runner available (install function-runner, `pip install wasmtime`, or wasmtime CLI)",
            "profiles": [],
        }

    suite_work = work_dir / "suite-shopify"
    suite_work.mkdir(parents=True, exist_ok=True)

    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    # Pre-fetch Cargo.lock & crate dependencies once outside the timed region.
    fetch_copy = suite_work / "fetch-copy"
    copy_project_tree(src_dir, fetch_copy, ignore_names=(".git",), ignore_root_only=("target",))
    subprocess.run([cargo_bin, f"+{toolchain}", "fetch", "-q"], cwd=fetch_copy, env=base_env, capture_output=True)
    shared_lock = fetch_copy / "Cargo.lock" if (fetch_copy / "Cargo.lock").is_file() else None

    carts = {n: make_shopify_cart(n) for n in SHOPIFY_CART_SIZES}
    has_wasm_tools = bool(shutil.which("wasm-tools", path=base_env.get("PATH")))

    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]

    profile_rows: list[dict[str, Any]] = []
    for prof in selected_profiles:
        is_std = prof in SHOPIFY_STD_PROFILES
        base_prof = SHOPIFY_STD_PROFILES[prof] if is_std else prof
        prof_overrides = SHOPIFY_PROFILES[base_prof]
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
                copy_project_tree(src_dir, proj_copy, ignore_names=(".git",), ignore_root_only=("target",))
                if shared_lock and not (proj_copy / "Cargo.lock").is_file():
                    shutil.copy2(shared_lock, proj_copy / "Cargo.lock")

                fhome.mkdir(parents=True, exist_ok=True)
                os.chmod(fhome, 0o700)

                v_env = dict(base_env)
                v_env["CARGO_TARGET_DIR"] = str(tdir)
                v_env["CARGO_BUILD_BUILD_DIR"] = str(bdir)
                v_env["FORGE_HOME"] = str(fhome)
                v_env["FORGE_STORE"] = str(fstore)
                for k, v in prof_overrides.items():
                    v_env[f"CARGO_PROFILE_RELEASE_{k}"] = v
                if plugin is not None:
                    v_env["FORGE_BACKEND"] = str(plugin)
                    if is_std:
                        v_env["FORGE_BUILD_STD"] = "1"

                cmd = prefix_cmd + ["build", "--release", "--target", SHOPIFY_TARGET]
                clean = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
                clean_fb = (
                    parse_forge_fallbacks(clean["stderr"])
                    if plugin is not None
                    else {"count": 0, "crates": [], "whole_build_fallback": False, "whole_build_reason": None}
                )
                clean_whole_fb = bool(clean_fb.get("whole_build_fallback"))
                wasm_path = tdir / SHOPIFY_TARGET / "release" / "shopify-function-bench.wasm"
                clean_ok = clean["returncode"] == 0 and not clean_whole_fb and wasm_path.is_file()

                clean_err: str | None = None
                if clean["returncode"] != 0:
                    clean_err = extract_error_snippet(clean["stderr"] or clean["stdout"])
                elif clean_whole_fb:
                    clean_err = (
                        f"whole-build LLVM fallback: "
                        f"{clean_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                    )
                elif not wasm_path.is_file():
                    clean_err = f"expected wasm artifact not produced: {wasm_path.name}"

                entry: dict[str, Any] = {
                    "status": "ok" if clean_ok else "failed",
                    "clean_wall_s": round(clean["wall_s"], 4),
                    "clean_cpu_s": round(clean["cpu_s"], 4),
                    "incr_wall_s": None,
                    "incr_cpu_s": None,
                    "wasm_size_bytes": None,
                    "size_limit_pct": None,
                    "gzip_size_bytes": None,
                    "code_bytes": None,
                    "static_instrs": None,
                    "locals": None,
                    "exec_3": None,
                    "exec_50": None,
                    "exec_200": None,
                    "output_matches_cargo": False,
                    "runtime_error": None,
                    "fallbacks": clean_fb["count"],
                    "whole_build_fallback": clean_whole_fb,
                    "fallback_details": clean_fb,
                    "error": clean_err,
                }

                if clean_ok:
                    data = wasm_path.read_bytes()
                    entry["wasm_size_bytes"] = len(data)
                    entry["size_limit_pct"] = round(100.0 * len(data) / SHOPIFY_SIZE_LIMIT, 2)
                    entry["gzip_size_bytes"] = len(gzip.compress(data, compresslevel=9))

                    stats = measure_wasm_code_stats(wasm_path, base_env)
                    if stats:
                        entry["code_bytes"] = stats.get("code_bytes")
                        entry["static_instrs"] = stats.get("static_instrs")
                        entry["locals"] = stats.get("locals")

                    # Execute on deterministic 3 / 50 / 200-line carts.
                    outs_for_variant: dict[int, bytes] = {}
                    for n in SHOPIFY_CART_SIZES:
                        try:
                            out_bytes, instr_count = runner.run(wasm_path, carts[n], timeout=timeout)
                            entry[f"exec_{n}"] = instr_count
                            outs_for_variant[n] = out_bytes
                        except Exception as exc:
                            rt_err = f"cart {n}L: {exc}"
                            entry["runtime_error"] = rt_err
                            entry["status"] = "failed"
                            entry["error"] = f"wasm execution failed ({rt_err})"
                            break
                    if entry["runtime_error"] is None:
                        variant_outputs[label] = outs_for_variant

                    # Incremental rebuild after touching src/main.rs ONLY inside temp proj_copy.
                    leaf = proj_copy / "src" / "main.rs"
                    if entry["status"] == "ok" and leaf.is_file() and not leaf.is_symlink():
                        orig_text = leaf.read_text(encoding="utf-8", errors="replace")
                        leaf.write_text(orig_text + "\n// forge-bench incr touch\n", encoding="utf-8")
                        incr = run_timed(cmd, cwd=proj_copy, env=v_env, timeout=timeout)
                        incr_fb = (
                            parse_forge_fallbacks(incr["stderr"])
                            if plugin is not None
                            else {"whole_build_fallback": False}
                        )
                        if incr["returncode"] == 0 and not incr_fb.get("whole_build_fallback"):
                            entry["incr_wall_s"] = round(incr["wall_s"], 4)
                            entry["incr_cpu_s"] = round(incr["cpu_s"], 4)
                        elif incr_fb.get("whole_build_fallback"):
                            entry["status"] = "failed"
                            entry["whole_build_fallback"] = True
                            entry["error"] = (
                                f"incr rebuild whole-build LLVM fallback: "
                                f"{incr_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                            )
                        else:
                            entry["status"] = "failed"
                            entry["error"] = (
                                f"incr rebuild failed: {extract_error_snippet(incr['stderr'] or incr['stdout'])}"
                            )

                v_results[label] = entry
            finally:
                cleanup_directory(proj_copy)
                cleanup_directory(tdir)
                cleanup_directory(bdir)
                cleanup_directory(fhome)
                cleanup_directory(fstore)

        # Strict byte-identical JSON stdout verification across cargo, baseline, and head on all 3 carts.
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
                        json_mismatches.append(
                            {
                                "cart_lines": n,
                                "variant": label,
                                "detail": f"JSON stdout differed from cargo on {n}L cart ({len(v_outs[n])}B vs {len(cargo_outs[n])}B)",
                            }
                        )
                v_results[label]["output_matches_cargo"] = matches_all
            else:
                v_results[label]["output_matches_cargo"] = False

        identical_json = (
            len(json_mismatches) == 0
            and all(len(variant_outputs.get(k, {})) == len(SHOPIFY_CART_SIZES) for k in ("cargo", "baseline", "head"))
        )

        prof_status = "ok"
        if any(v_results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")):
            prof_status = "failed"
        elif not identical_json:
            prof_status = "output_mismatch"

        profile_rows.append(
            {
                "profile": prof,
                "build_std": is_std,
                "status": prof_status,
                "identical_json": identical_json,
                "json_mismatches": json_mismatches,
                "cargo": v_results["cargo"],
                "baseline": v_results["baseline"],
                "head": v_results["head"],
            }
        )

    cleanup_directory(fetch_copy)

    overall_status = "ok"
    if any(r["status"] == "failed" for r in profile_rows):
        overall_status = "failed"
    elif any(r["status"] == "output_mismatch" for r in profile_rows):
        overall_status = "output_mismatch"

    return {
        "status": overall_status,
        "toolchain": toolchain,
        "target": SHOPIFY_TARGET,
        "runner": runner.name,
        "wasm_tools": has_wasm_tools,
        "size_limit_bytes": SHOPIFY_SIZE_LIMIT,
        "instr_limit": SHOPIFY_INSTR_LIMIT,
        "cart_sizes": list(SHOPIFY_CART_SIZES),
        "profiles": profile_rows,
    }


# ---------------------------------------------------------------------------
# Suite 4.5: poquelin (real-world multi-crate workflow suite)
# ---------------------------------------------------------------------------


def merge_fallback_details(details_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple ``parse_forge_fallbacks`` dicts, deduplicating crates by name."""
    seen: dict[str, dict[str, Any]] = {}
    whole_build = False
    whole_reason: str | None = None
    for det in details_list:
        if not isinstance(det, dict):
            continue
        if det.get("whole_build_fallback"):
            whole_build = True
            if not whole_reason and det.get("whole_build_reason"):
                whole_reason = str(det["whole_build_reason"])
        for entry in det.get("crates") or []:
            if not isinstance(entry, dict):
                continue
            krate = str(entry.get("crate") or "").strip()
            if krate and krate not in seen:
                seen[krate] = dict(entry)
    crates = list(seen.values())
    count = len(crates)
    if whole_build and count == 0:
        count = 1
    return {
        "count": count,
        "whole_build_fallback": whole_build,
        "whole_build_reason": whole_reason,
        "crates": crates,
    }


def summarize_timed_runs(
    runs: list[dict[str, Any]],
    *,
    check_fallbacks: bool = False,
) -> dict[str, Any]:
    """Summarize repeated ``run_timed`` results with sound CPU medians and failure exclusion.

    - CPU time per run is computed as ``utime_i + stime_i`` first, and the median is
      ``median(utime_i + stime_i)`` (never ``median(utime) + median(stime)``).
    - Failed runs (``returncode != 0``, ``timed_out``, or whole-build LLVM fallback)
      are strictly excluded from ``wall_samples_s``, ``cpu_samples_s``, and medians,
      and mark the scenario status as ``"failed"`` so fast crashes never look like
      speedups.
    - All run logs (including failed runs) are scanned for Forge LLVM fallback warnings
      when ``check_fallbacks`` is True.
    """
    if not runs:
        return {
            "status": "skipped",
            "runs_total": 0,
            "runs_ok": 0,
            "runs_failed": 0,
            "wall_median_s": None,
            "wall_min_s": None,
            "wall_max_s": None,
            "wall_samples_s": [],
            "cpu_median_s": None,
            "cpu_min_s": None,
            "cpu_max_s": None,
            "cpu_samples_s": [],
            "fallbacks": 0,
            "whole_build_fallback": False,
            "fallback_details": {
                "count": 0,
                "whole_build_fallback": False,
                "whole_build_reason": None,
                "crates": [],
            },
            "error": None,
        }

    wall_samples: list[float] = []
    cpu_samples: list[float] = []
    fb_list: list[dict[str, Any]] = []
    runs_ok = 0
    runs_failed = 0
    first_error: str | None = None

    for run in runs:
        combined_out = "\n".join(p for p in (run.get("stderr") or "", run.get("stdout") or "") if p)
        if check_fallbacks:
            fb = parse_forge_fallbacks(combined_out)
            fb_list.append(fb)
            whole_fb = bool(fb.get("whole_build_fallback"))
        else:
            fb = {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []}
            whole_fb = False

        rc = run.get("returncode")
        timed_out = bool(run.get("timed_out"))
        ok = (rc == 0) and not timed_out and not whole_fb
        if ok:
            runs_ok += 1
            if run.get("wall_s") is not None:
                wall_samples.append(max(0.0, float(run["wall_s"])))
            if run.get("utime_s") is not None and run.get("stime_s") is not None:
                cpu_i = max(0.0, float(run["utime_s"])) + max(0.0, float(run["stime_s"]))
                cpu_samples.append(cpu_i)
            elif run.get("cpu_s") is not None:
                cpu_samples.append(max(0.0, float(run["cpu_s"])))
        else:
            runs_failed += 1
            if first_error is None:
                if whole_fb:
                    first_error = (
                        f"whole-build LLVM fallback: "
                        f"{fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                    )
                elif timed_out:
                    first_error = extract_error_snippet(combined_out) or "timed out"
                else:
                    snippet = extract_error_snippet(combined_out)
                    first_error = snippet or f"exit code {rc}"

    merged_fb = merge_fallback_details(fb_list) if check_fallbacks else {
        "count": 0,
        "whole_build_fallback": False,
        "whole_build_reason": None,
        "crates": [],
    }
    wall_stats = summarize_samples(wall_samples)
    cpu_stats = summarize_samples(cpu_samples)

    return {
        "status": "ok" if runs_failed == 0 else "failed",
        "runs_total": len(runs),
        "runs_ok": runs_ok,
        "runs_failed": runs_failed,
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
    """Apply a 1-line body-only edit inside private ``describe_too_large`` (unchanged public interface)."""
    if original_text.count(POQUELIN_BODY_EDIT_NEEDLE) != 1:
        raise ValueError(
            f"expected exactly 1 occurrence of body edit target in {POQUELIN_BODY_EDIT_REL_PATH}"
        )
    replacement = f'format!("{{what}} is {{size}} {{unit}}, above the limit of {{limit}} {{unit}} [{tag}]")'
    updated = original_text.replace(POQUELIN_BODY_EDIT_NEEDLE, replacement, 1)
    (proj_dir / POQUELIN_BODY_EDIT_REL_PATH).write_text(updated, encoding="utf-8")


def _apply_poquelin_iface_edit(proj_dir: Path, original_text: str, delta: int) -> None:
    """Apply a 1-line public const edit to ``MAINTENANCE_LOCK`` (changes crate rmeta / dependents)."""
    if original_text.count(POQUELIN_IFACE_EDIT_NEEDLE) != 1:
        raise ValueError(
            f"expected exactly 1 occurrence of interface edit target in {POQUELIN_IFACE_EDIT_REL_PATH}"
        )
    replacement = f"pub const MAINTENANCE_LOCK: i64 = 0x706f_7175_656c_696e + {delta};"
    updated = original_text.replace(POQUELIN_IFACE_EDIT_NEEDLE, replacement, 1)
    (proj_dir / POQUELIN_IFACE_EDIT_REL_PATH).write_text(updated, encoding="utf-8")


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
    """Run the 3-way multi-crate ``poquelin`` workflow benchmark suite.

    Measures 8 distinct developer scenarios across ``cargo`` (LLVM), ``forge baseline``,
    and ``forge head`` with isolated ``FORGE_HOME`` (isolating both ``store`` and
    ``native-cache``), interleaved multi-run repetitions, ``median(user_i + sys_i)`` CPU
    aggregation, strict failed-run exclusion, allocated-block accounting (``st_blocks * 512``;
    hardlinks deduped, reflinks not detected), and full LLVM fallback scanning across
    every scenario log including ``second-checkout``.
    """
    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
        }

    noop_runs = max(1, int(noop_runs))
    edit_runs = max(1, int(edit_runs))
    test_edit_runs = max(1, int(test_edit_runs))

    base_env = clean_base_env()
    # Developer-workflow suite: measure Cargo's real profile defaults (dev = incremental,
    # release = non-incremental) for all three variants. A CI-wide CARGO_INCREMENTAL=0
    # would disable Cargo's incremental reuse in the edit-* scenarios and also switch
    # Forge off its default cold-target path (forge-tool/src/front.rs `chosen`).
    for var in ("CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"):
        base_env.pop(var, None)
    if not ensure_toolchain_installed(toolchain, base_env):
        return {
            "status": "skipped",
            "reason": f"toolchain {toolchain} is not installed and could not be installed",
        }

    src_dir, clone_err = clone_or_use_repo(
        POQUELIN_REPO_URL,
        poquelin_dir,
        work_dir / "poquelin-origin",
        ref=poquelin_ref or None,
    )
    if not src_dir:
        return {"status": "skipped", "reason": clone_err or "failed to clone poquelin"}

    body_src = src_dir / POQUELIN_BODY_EDIT_REL_PATH
    iface_src = src_dir / POQUELIN_IFACE_EDIT_REL_PATH
    if not body_src.is_file() or not iface_src.is_file():
        return {
            "status": "error",
            "error": (
                f"poquelin checkout missing expected edit targets: "
                f"{POQUELIN_BODY_EDIT_REL_PATH}, {POQUELIN_IFACE_EDIT_REL_PATH}"
            ),
        }
    orig_body_text = body_src.read_text(encoding="utf-8", errors="replace")
    orig_iface_text = iface_src.read_text(encoding="utf-8", errors="replace")
    if orig_body_text.count(POQUELIN_BODY_EDIT_NEEDLE) != 1:
        return {
            "status": "error",
            "error": f"body edit anchor not found uniquely in {POQUELIN_BODY_EDIT_REL_PATH}",
        }
    if orig_iface_text.count(POQUELIN_IFACE_EDIT_NEEDLE) != 1:
        return {
            "status": "error",
            "error": f"interface edit anchor not found uniquely in {POQUELIN_IFACE_EDIT_REL_PATH}",
        }

    suite_work = work_dir / "suite-poquelin"
    suite_work.mkdir(parents=True, exist_ok=True)
    strip_scratch = suite_work / "strip-scratch"
    strip_scratch.mkdir(parents=True, exist_ok=True)

    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    # Pre-fetch crate dependencies once outside all timed measurements.
    fetch_copy = suite_work / "fetch-copy"
    copy_project_tree(src_dir, fetch_copy, ignore_names=(".git",), ignore_root_only=("target",))
    fetch_res = run_timed([cargo_bin, f"+{toolchain}", "fetch", "-q"], cwd=fetch_copy, env=base_env, timeout=timeout)
    if fetch_res.get("returncode") != 0 or fetch_res.get("timed_out"):
        cleanup_directory(fetch_copy)
        return {
            "status": "error",
            "error": f"poquelin cargo fetch failed (returncode={fetch_res.get('returncode')}, timed_out={fetch_res.get('timed_out')}): "
            + ((fetch_res.get("stderr") or fetch_res.get("stdout") or "").strip()[:300]),
        }
    shared_lock = fetch_copy / "Cargo.lock" if (fetch_copy / "Cargo.lock").is_file() else None
    cleanup_directory(fetch_copy)

    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]
    variant_meta: dict[str, dict[str, Any]] = {}
    scenario_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        label: {sc: [] for sc in POQUELIN_SCENARIOS} for label, _, _ in variants
    }
    extra_fb_details: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in variants}
    second_checkout_disk: dict[str, dict[str, Any] | None] = {label: None for label, _, _ in variants}
    release_bins: dict[str, dict[str, dict[str, int | None]]] = {label: {} for label, _, _ in variants}

    for label, prefix_cmd, plugin in variants:
        proj1 = suite_work / f"proj-{label}-1"
        copy_project_tree(src_dir, proj1, ignore_names=(".git",), ignore_root_only=("target",))
        if shared_lock and not (proj1 / "Cargo.lock").is_file():
            shutil.copy2(shared_lock, proj1 / "Cargo.lock")

        tdir1 = suite_work / f"target-{label}-1"
        tdir2 = suite_work / f"target-{label}-2"
        fhome: Path | None = None

        # Do NOT set CARGO_BUILD_BUILD_DIR: forge-tool::front::cold_target() treats a
        # set CARGO_BUILD_BUILD_DIR as non-cold and skips storing workspace crates.
        env1 = dict(base_env)
        env1.pop("CARGO_BUILD_BUILD_DIR", None)
        env1["CARGO_TARGET_DIR"] = str(tdir1)
        env2 = dict(base_env)
        env2.pop("CARGO_BUILD_BUILD_DIR", None)
        env2["CARGO_TARGET_DIR"] = str(tdir2)

        if plugin is not None:
            fhome = (suite_work / f"forge-home-{label}").resolve()
            fhome.mkdir(parents=True, exist_ok=True)
            os.chmod(fhome, 0o700)
            fstore = fhome / "store"
            for ve in (env1, env2):
                ve["FORGE_HOME"] = str(fhome)
                ve["FORGE_STORE"] = str(fstore)
                ve["FORGE_BACKEND"] = str(plugin)
                ve["FORGE_NATIVE_CACHE"] = "1"
            env2["FORGE_VERBOSE"] = "1"

        variant_meta[label] = {
            "prefix_cmd": prefix_cmd,
            "plugin": plugin,
            "is_forge": plugin is not None,
            "proj1": proj1,
            "tdir1": tdir1,
            "proj2": suite_work / f"proj-{label}-2",
            "tdir2": tdir2,
            "fhome": fhome,
            "env1": env1,
            "env2": env2,
        }

    def _order(labels: list[str], round_idx: int) -> list[str]:
        if not labels:
            return []
        shift = round_idx % len(labels)
        return labels[shift:] + labels[:shift]

    def _run_sync_build(label: str) -> None:
        meta = variant_meta[label]
        res = run_timed(
            meta["prefix_cmd"] + ["build", "--workspace"],
            cwd=meta["proj1"],
            env=meta["env1"],
            timeout=timeout,
        )
        if meta["is_forge"]:
            combined_out = "\n".join(p for p in (res.get("stderr") or "", res.get("stdout") or "") if p)
            extra_fb_details[label].append(parse_forge_fallbacks(combined_out))

    all_labels = [label for label, _, _ in variants]

    # 1. cold-build: fresh workspace debug build
    active_labels: list[str] = []
    for label in all_labels:
        meta = variant_meta[label]
        res = run_timed(
            meta["prefix_cmd"] + ["build", "--workspace"],
            cwd=meta["proj1"],
            env=meta["env1"],
            timeout=timeout,
        )
        scenario_runs[label]["cold-build"].append(res)
        cold_sum = summarize_timed_runs([res], check_fallbacks=meta["is_forge"])
        if cold_sum["status"] == "ok":
            active_labels.append(label)

    # 2. noop: repeated no-op workspace builds (interleaved across variants)
    for r in range(noop_runs):
        for label in _order(active_labels, r):
            meta = variant_meta[label]
            res = run_timed(
                meta["prefix_cmd"] + ["build", "--workspace"],
                cwd=meta["proj1"],
                env=meta["env1"],
                timeout=timeout,
            )
            scenario_runs[label]["noop"].append(res)

    # 3. second-checkout + explicit 1st & 2nd edits after worktree restore:
    # Fresh second checkout built against warm FORGE_HOME store. Run right after
    # cold-build + noop so checkout1_target, checkout2_target, and forge_home contain
    # pure dev `build --workspace` artifacts for apples-to-apples CoW allocated-block
    # accounting. Immediately before cleaning up checkout 2, time 1-line edit run 1
    # (`edit-first-after-worktree`) and run 2 (`edit-second-after-worktree`) explicitly
    # (never averaged/medianed together) so any cold-incremental 1st-edit spike is caught.
    for label in active_labels:
        meta = variant_meta[label]
        proj2 = meta["proj2"]
        copy_project_tree(src_dir, proj2, ignore_names=(".git",), ignore_root_only=("target",))
        if shared_lock and not (proj2 / "Cargo.lock").is_file():
            shutil.copy2(shared_lock, proj2 / "Cargo.lock")
        res = run_timed(
            meta["prefix_cmd"] + ["build", "--workspace"],
            cwd=proj2,
            env=meta["env2"],
            timeout=timeout,
        )
        scenario_runs[label]["second-checkout"].append(res)
        c1_disk = measure_disk_usage(meta["tdir1"])
        c2_disk = measure_disk_usage(meta["tdir2"])
        fh_disk = measure_disk_usage(meta["fhome"]) if meta["fhome"] is not None else None
        combined_paths = [meta["tdir1"], meta["tdir2"]]
        if meta["fhome"] is not None:
            combined_paths.append(meta["fhome"])
        second_checkout_disk[label] = {
            "checkout1_target": c1_disk,
            "checkout2_target": c2_disk,
            "forge_home": fh_disk,
            "combined": measure_disk_usage(combined_paths),
        }
        sc2_sum = summarize_timed_runs([res], check_fallbacks=meta["is_forge"])
        if sc2_sum["status"] == "ok":
            _apply_poquelin_body_edit(proj2, orig_body_text, "wt-first-edit")
            res_e1 = run_timed(
                meta["prefix_cmd"] + ["build", "--workspace"],
                cwd=proj2,
                env=meta["env2"],
                timeout=timeout,
            )
            scenario_runs[label]["edit-first-after-worktree"].append(res_e1)
            e1_sum = summarize_timed_runs([res_e1], check_fallbacks=meta["is_forge"])
            if e1_sum["status"] == "ok":
                _apply_poquelin_body_edit(proj2, orig_body_text, "wt-second-edit")
                res_e2 = run_timed(
                    meta["prefix_cmd"] + ["build", "--workspace"],
                    cwd=proj2,
                    env=meta["env2"],
                    timeout=timeout,
                )
                scenario_runs[label]["edit-second-after-worktree"].append(res_e2)
        cleanup_directory(proj2)
        cleanup_directory(meta["tdir2"])

    # 4. edit-build-body: 1-line body-only edit (public/const interface unchanged), interleaved
    for r in range(1, edit_runs + 1):
        for label in active_labels:
            _apply_poquelin_body_edit(variant_meta[label]["proj1"], orig_body_text, f"body-{r}")
        for label in _order(active_labels, r - 1):
            meta = variant_meta[label]
            res = run_timed(
                meta["prefix_cmd"] + ["build", "--workspace"],
                cwd=meta["proj1"],
                env=meta["env1"],
                timeout=timeout,
            )
            scenario_runs[label]["edit-build-body"].append(res)

    for label in active_labels:
        (variant_meta[label]["proj1"] / POQUELIN_BODY_EDIT_REL_PATH).write_text(orig_body_text, encoding="utf-8")
        _run_sync_build(label)

    # 5. edit-build-iface: 1-line public const edit (triggers dependent crate rebuilds), interleaved
    for r in range(1, edit_runs + 1):
        for label in active_labels:
            _apply_poquelin_iface_edit(variant_meta[label]["proj1"], orig_iface_text, r)
        for label in _order(active_labels, r - 1):
            meta = variant_meta[label]
            res = run_timed(
                meta["prefix_cmd"] + ["build", "--workspace"],
                cwd=meta["proj1"],
                env=meta["env1"],
                timeout=timeout,
            )
            scenario_runs[label]["edit-build-iface"].append(res)

    for label in active_labels:
        (variant_meta[label]["proj1"] / POQUELIN_IFACE_EDIT_REL_PATH).write_text(orig_iface_text, encoding="utf-8")
        _run_sync_build(label)

    # 6. first-test-build: compile all workspace test binaries (--no-run)
    for label in active_labels:
        meta = variant_meta[label]
        res = run_timed(
            meta["prefix_cmd"] + ["test", "--workspace", "--no-run"],
            cwd=meta["proj1"],
            env=meta["env1"],
            timeout=timeout,
        )
        scenario_runs[label]["first-test-build"].append(res)

    # 7. edit-test-build: 1-line body edit + test --workspace --no-run, interleaved
    for r in range(1, test_edit_runs + 1):
        for label in active_labels:
            _apply_poquelin_body_edit(variant_meta[label]["proj1"], orig_body_text, f"test-body-{r}")
        for label in _order(active_labels, r - 1):
            meta = variant_meta[label]
            res = run_timed(
                meta["prefix_cmd"] + ["test", "--workspace", "--no-run"],
                cwd=meta["proj1"],
                env=meta["env1"],
                timeout=timeout,
            )
            scenario_runs[label]["edit-test-build"].append(res)

    for label in active_labels:
        (variant_meta[label]["proj1"] / POQUELIN_BODY_EDIT_REL_PATH).write_text(orig_body_text, encoding="utf-8")

    # 8. release: build --release --workspace + release binary sizes
    for label in active_labels:
        meta = variant_meta[label]
        res = run_timed(
            meta["prefix_cmd"] + ["build", "--release", "--workspace"],
            cwd=meta["proj1"],
            env=meta["env1"],
            timeout=timeout,
        )
        scenario_runs[label]["release"].append(res)
        rel_sum = summarize_timed_runs([res], check_fallbacks=meta["is_forge"])
        if rel_sum["status"] == "ok":
            for bin_name in POQUELIN_RELEASE_BINARIES:
                bpath = find_release_binary(meta["tdir1"], preferred_name=bin_name)
                if bpath and bpath.is_file() and bpath.stem == bin_name:
                    release_bins[label][bin_name] = {
                        "binary_size_bytes": bpath.stat().st_size,
                        "stripped_size_bytes": stripped_size_bytes(bpath, strip_scratch),
                    }
                else:
                    release_bins[label][bin_name] = {
                        "binary_size_bytes": None,
                        "stripped_size_bytes": None,
                    }

    # Assemble per-variant results in canonical POQUELIN_SCENARIOS order.
    results: dict[str, Any] = {}
    for label, _, plugin in variants:
        is_forge = plugin is not None
        sc_map: dict[str, Any] = {}
        all_fb_list: list[dict[str, Any]] = list(extra_fb_details[label])
        fb_by_scenario: dict[str, dict[str, Any]] = {}
        first_err: str | None = None
        any_failed = False

        for sc_name in POQUELIN_SCENARIOS:
            runs = scenario_runs[label][sc_name]
            if runs:
                sc_sum = summarize_timed_runs(runs, check_fallbacks=is_forge)
                if is_forge and sc_name in ("second-checkout", "edit-first-after-worktree", "edit-second-after-worktree"):
                    st_list = [
                        parse_forge_store_stats(
                            "\n".join(p for p in (r.get("stderr") or "", r.get("stdout") or "") if p)
                        )
                        for r in runs
                    ]
                    merged_st = merge_forge_store_stats(st_list)
                    if merged_st["source"] != "none":
                        sc_sum["store_stats"] = merged_st
            else:
                skip_reason = (
                    "skipped after second-checkout or prior worktree-edit failure"
                    if sc_name in ("edit-first-after-worktree", "edit-second-after-worktree")
                    and label in active_labels
                    else "skipped after cold-build failure"
                )
                sc_sum = _skipped_poquelin_scenario(skip_reason)
            if sc_name == "second-checkout" and second_checkout_disk[label] is not None:
                sc_sum["disk"] = second_checkout_disk[label]
            sc_map[sc_name] = sc_sum

            if is_forge:
                fb_det = sc_sum["fallback_details"]
                all_fb_list.append(fb_det)
                if fb_det.get("count", 0) > 0 or fb_det.get("whole_build_fallback"):
                    fb_by_scenario[sc_name] = fb_det
            if sc_sum["status"] == "failed":
                any_failed = True
                if first_err is None:
                    first_err = f"{sc_name}: {sc_sum.get('error') or 'failed'}"

        e1_w = sc_map.get("edit-first-after-worktree", {}).get("wall_median_s")
        e2_w = sc_map.get("edit-second-after-worktree", {}).get("wall_median_s")
        first_vs_second_ratio = (
            round(float(e1_w) / float(e2_w), 3)
            if (
                sc_map.get("edit-first-after-worktree", {}).get("status") == "ok"
                and sc_map.get("edit-second-after-worktree", {}).get("status") == "ok"
                and e1_w is not None
                and e2_w is not None
                and float(e2_w) > 0.0
            )
            else None
        )

        merged_fb = merge_fallback_details(all_fb_list) if is_forge else {
            "count": 0,
            "whole_build_fallback": False,
            "whole_build_reason": None,
            "crates": [],
        }
        if merged_fb.get("whole_build_fallback"):
            any_failed = True
            if first_err is None:
                first_err = (
                    f"whole-build LLVM fallback: "
                    f"{merged_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                )

        results[label] = {
            "status": "failed" if any_failed else "ok",
            "scenarios": sc_map,
            "first_vs_second_edit_ratio": first_vs_second_ratio,
            "release_binaries": release_bins[label],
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

    overall_status = "ok"
    if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")):
        overall_status = "failed"

    return {
        "status": overall_status,
        "repo_url": POQUELIN_REPO_URL,
        "ref": poquelin_ref or "HEAD",
        "toolchain": toolchain,
        "scenarios": list(POQUELIN_SCENARIOS),
        "config": {
            "noop_runs": noop_runs,
            "edit_runs": edit_runs,
            "test_edit_runs": test_edit_runs,
            "body_edit_file": POQUELIN_BODY_EDIT_REL_PATH,
            "iface_edit_file": POQUELIN_IFACE_EDIT_REL_PATH,
            "cargo_incremental": "profile-default",
        },
        "cargo": results["cargo"],
        "baseline": results["baseline"],
        "head": results["head"],
    }


# ---------------------------------------------------------------------------
# Suite 4.6: worktree-stress (multi-worktree parallel & first-edit suite)
# ---------------------------------------------------------------------------


def prepare_worktree_stress_workspace(dest_dir: Path) -> Path:
    """Create a deterministic, self-contained 3-crate workspace for ``worktree-stress``.

    Layout:
      - ``crates/wt-core``   : upstream workspace lib (8 modules using serde/serde_json/regex)
      - ``crates/wt-engine`` : primary edited workspace lib (16 modules + edit anchor in lib.rs)
      - ``crates/wt-app``    : downstream binary crate exercising both libraries

    Uses Cargo's dev profile with ``incremental = true`` and ``debug = "line-tables-only"``
    so cold-incremental first-edit spikes, store restore transfer modes, and 4-way
    concurrent ``rustc`` peak RSS are directly observable while keeping total runtime fast.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "Cargo.toml").write_text(
        '[workspace]\n'
        'resolver = "2"\n'
        'members = ["crates/wt-core", "crates/wt-engine", "crates/wt-app"]\n\n'
        '[workspace.package]\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[workspace.dependencies]\n'
        'regex = "1"\n'
        'serde = { version = "1", features = ["derive"] }\n'
        'serde_json = "1"\n\n'
        '[profile.dev]\n'
        'debug = "line-tables-only"\n'
        'incremental = true\n',
        encoding="utf-8",
    )

    core_src = dest_dir / "crates" / "wt-core" / "src"
    core_src.mkdir(parents=True, exist_ok=True)
    (dest_dir / "crates" / "wt-core" / "Cargo.toml").write_text(
        '[package]\n'
        'name = "wt-core"\n'
        'version.workspace = true\n'
        'edition.workspace = true\n\n'
        '[dependencies]\n'
        'regex.workspace = true\n'
        'serde.workspace = true\n'
        'serde_json.workspace = true\n',
        encoding="utf-8",
    )
    core_mods = [f"m{i:02d}" for i in range(8)]
    for idx, mod_name in enumerate(core_mods):
        arms = "\n".join(
            f"        {k} => acc.wrapping_mul(31).wrapping_add({(idx + 1) * (k + 3)}u64),"
            for k in range(16)
        )
        (core_src / f"{mod_name}.rs").write_text(
            'use serde::{Deserialize, Serialize};\n\n'
            '#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
            f'pub struct CoreRecord{idx:02d} {{\n'
            '    pub id: u64,\n'
            '    pub label: String,\n'
            '    pub tags: Vec<String>,\n'
            '    pub weight: i64,\n'
            '    pub active: bool,\n'
            '}\n\n'
            '#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
            f'pub enum CoreEvent{idx:02d} {{\n'
            f'    Created(CoreRecord{idx:02d}),\n'
            '    Updated { id: u64, delta: i64 },\n'
            '    Deleted(u64),\n'
            '}\n\n'
            f'pub fn evaluate(seed: u64) -> u64 {{\n'
            f'    let rec = CoreRecord{idx:02d} {{\n'
            f'        id: seed ^ {idx + 1}u64,\n'
            f'        label: format!("core-{idx:02d}-{{seed}}"),\n'
            f'        tags: vec!["alpha".to_string(), format!("t{{}}", seed % {idx + 3})],\n'
            f'        weight: (seed as i64).wrapping_add({idx * 17}),\n'
            f'        active: seed % 2 == {idx % 2},\n'
            '    };\n'
            f'    let ev = CoreEvent{idx:02d}::Created(rec.clone());\n'
            '    let encoded = serde_json::to_string(&ev).unwrap_or_default();\n'
            f'    let decoded: Option<CoreEvent{idx:02d}> = serde_json::from_str(&encoded).ok();\n'
            '    let re = regex::Regex::new(r"[a-z]+-[0-9]+").unwrap();\n'
            '    let mut acc = encoded.len() as u64 + re.find_iter(&encoded).count() as u64;\n'
            '    if decoded.is_some() {\n'
            '        acc = acc.wrapping_add(rec.id);\n'
            '    }\n'
            '    match (seed + acc) % 16 {\n'
            f'{arms}\n'
            '        _ => acc,\n'
            '    }\n'
            '}\n',
            encoding="utf-8",
        )
    core_lib_lines = [f"pub mod {m};" for m in core_mods]
    core_lib_lines.append("")
    core_lib_lines.append("pub fn digest_all(seed: u64) -> u64 {")
    core_lib_lines.append("    let mut acc = seed;")
    for m in core_mods:
        core_lib_lines.append(f"    acc = acc.wrapping_add({m}::evaluate(acc));")
    core_lib_lines.append("    acc")
    core_lib_lines.append("}")
    (core_src / "lib.rs").write_text("\n".join(core_lib_lines) + "\n", encoding="utf-8")

    engine_src = dest_dir / "crates" / "wt-engine" / "src"
    engine_src.mkdir(parents=True, exist_ok=True)
    (dest_dir / "crates" / "wt-engine" / "Cargo.toml").write_text(
        '[package]\n'
        'name = "wt-engine"\n'
        'version.workspace = true\n'
        'edition.workspace = true\n\n'
        '[dependencies]\n'
        'wt-core = { path = "../wt-core" }\n'
        'regex.workspace = true\n'
        'serde.workspace = true\n'
        'serde_json.workspace = true\n',
        encoding="utf-8",
    )
    engine_mods = [f"s{i:02d}" for i in range(16)]
    for idx, mod_name in enumerate(engine_mods):
        arms = "\n".join(
            f"        {k} => acc.wrapping_mul(131).wrapping_add({(idx + 5) * (k + 7)}u64),"
            for k in range(24)
        )
        (engine_src / f"{mod_name}.rs").write_text(
            'use serde::{Deserialize, Serialize};\n\n'
            '#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
            f'pub struct StagePayload{idx:02d} {{\n'
            '    pub step_id: u64,\n'
            '    pub name: String,\n'
            '    pub inputs: Vec<String>,\n'
            '    pub metrics: Vec<i64>,\n'
            '    pub retry_limit: u32,\n'
            '}\n\n'
            '#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]\n'
            f'pub enum StageOutcome{idx:02d} {{\n'
            f'    Completed(StagePayload{idx:02d}),\n'
            '    Deferred { after_ms: u64, reason: String },\n'
            '    Failed(String),\n'
            '}\n\n'
            f'pub fn step(seed: u64) -> u64 {{\n'
            f'    let payload = StagePayload{idx:02d} {{\n'
            f'        step_id: seed.wrapping_add({idx + 11}u64),\n'
            f'        name: format!("stage-{idx:02d}-{{}}", seed % 97),\n'
            f'        inputs: vec![format!("in-{idx:02d}"), format!("k{{}}", seed % 13)],\n'
            f'        metrics: vec![(seed % 100) as i64, {idx * 11}i64, -{(idx + 1) * 3}i64],\n'
            f'        retry_limit: {(idx % 5) + 1},\n'
            '    };\n'
            f'    let outcome = if seed % 3 == 0 {{\n'
            f'        StageOutcome{idx:02d}::Completed(payload)\n'
            '    } else {\n'
            f'        StageOutcome{idx:02d}::Deferred {{ after_ms: (seed % 500) + {idx + 1}u64, reason: payload.name }}\n'
            '    };\n'
            '    let encoded = serde_json::to_string(&outcome).unwrap_or_default();\n'
            f'    let back: Result<StageOutcome{idx:02d}, _> = serde_json::from_str(&encoded);\n'
            '    let re = regex::Regex::new(r"(?:stage|in)-[0-9]+").unwrap();\n'
            '    let mut acc = encoded.len() as u64 + re.find_iter(&encoded).count() as u64;\n'
            '    if let Ok(parsed) = back {\n'
            f'        if let StageOutcome{idx:02d}::Completed(p) = parsed {{\n'
            '            acc = acc.wrapping_add(p.step_id);\n'
            '        }\n'
            '    }\n'
            '    match (seed ^ acc) % 24 {\n'
            f'{arms}\n'
            '        _ => acc,\n'
            '    }\n'
            '}\n',
            encoding="utf-8",
        )
    engine_lib_lines = [f"pub mod {m};" for m in engine_mods]
    engine_lib_lines.extend(
        [
            "",
            "pub fn engine_banner() -> String {",
            f"    {WORKTREE_STRESS_EDIT_NEEDLE}",
            "}",
            "",
            "pub fn run_engine(seed: u64) -> (String, u64) {",
            "    let mut acc = wt_core::digest_all(seed);",
            *[f"    acc = acc.wrapping_add({m}::step(acc));" for m in engine_mods],
            "    (engine_banner(), acc)",
            "}",
        ]
    )
    (engine_src / "lib.rs").write_text("\n".join(engine_lib_lines) + "\n", encoding="utf-8")

    app_src = dest_dir / "crates" / "wt-app" / "src"
    app_src.mkdir(parents=True, exist_ok=True)
    (dest_dir / "crates" / "wt-app" / "Cargo.toml").write_text(
        '[package]\n'
        'name = "wt-app"\n'
        'version.workspace = true\n'
        'edition.workspace = true\n\n'
        '[dependencies]\n'
        'wt-core = { path = "../wt-core" }\n'
        'wt-engine = { path = "../wt-engine" }\n',
        encoding="utf-8",
    )
    (app_src / "main.rs").write_text(
        'fn main() {\n'
        '    let (banner, digest) = wt_engine::run_engine(42);\n'
        '    println!("{banner} {digest}");\n'
        '}\n\n'
        '#[cfg(test)]\n'
        'mod tests {\n'
        '    #[test]\n'
        '    fn engine_smoke() {\n'
        '        let (banner, digest) = wt_engine::run_engine(7);\n'
        '        assert!(banner.starts_with("wt-engine:"));\n'
        '        assert!(digest > 0);\n'
        '    }\n'
        '}\n',
        encoding="utf-8",
    )
    return dest_dir


def _init_local_git_repo(repo_dir: Path) -> None:
    """Initialize a standalone git repository in ``repo_dir`` with a single baseline commit."""
    git_run(repo_dir, ["init", "-q"])
    git_run(repo_dir, ["config", "user.name", "forge-bench"])
    git_run(repo_dir, ["config", "user.email", "forge-bench@example.invalid"])
    git_run(repo_dir, ["add", "-A"])
    git_run(
        repo_dir,
        [
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-q",
            "-m",
            "worktree-stress baseline",
        ],
    )


def _add_detached_git_worktree(origin_repo: Path, wt_dir: Path) -> None:
    """Create a fresh detached git worktree at ``wt_dir`` pointing to ``HEAD``."""
    if wt_dir.exists():
        cleanup_directory(wt_dir)
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    git_run(origin_repo, ["worktree", "add", "--quiet", "--detach", str(wt_dir), "HEAD"])


def _remove_git_worktree(origin_repo: Path, wt_dir: Path) -> None:
    """Remove a detached git worktree cleanly and prune stale worktree metadata."""
    try:
        git_run(origin_repo, ["worktree", "remove", "--force", str(wt_dir)], check=False)
    except OSError:
        pass
    if wt_dir.exists():
        cleanup_directory(wt_dir)
    try:
        git_run(origin_repo, ["worktree", "prune"], check=False)
    except OSError:
        pass


def _apply_worktree_stress_edit(
    wt_dir: Path,
    rel_path: str,
    original_text: str,
    tag: str,
    *,
    needle: str | None = None,
) -> None:
    """Apply a deterministic 1-line edit inside ``wt_dir / rel_path``."""
    target = wt_dir / rel_path
    if needle and original_text.count(needle) == 1:
        replacement = f'format!("wt-engine: {{}}", "wt-engine-body-{tag}")'
        updated = original_text.replace(needle, replacement, 1)
    else:
        updated = f'{original_text.rstrip()}\n#[allow(dead_code)]\nconst _FORGE_BENCH_WT_EDIT: &str = "{tag}";\n'
    target.write_text(updated, encoding="utf-8")


def _summarize_worktree_batch(
    batch: dict[str, Any],
    *,
    is_forge: bool,
    disk: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize a ``run_parallel_timed`` batch (1 or N concurrent worktrees)."""
    workers = list(batch.get("workers") or [])
    rss_info = dict(batch.get("rss") or {})
    if not workers:
        return {
            "status": "skipped",
            "parallel_workers": 0,
            "runs_total": 0,
            "runs_ok": 0,
            "runs_failed": 0,
            "wall_s": None,
            "wall_median_s": None,
            "worker_wall_s": [],
            "cpu_s": None,
            "cpu_median_s": None,
            "worker_cpu_s": [],
            "peak_rss_bytes": None,
            "peak_concurrent_rustc": 0,
            "peak_concurrent_procs": 0,
            "rss_samples": 0,
            "rss_sampler": rss_info.get("rss_sampler") or "none",
            "disk": disk,
            "store_stats": None,
            "fallbacks": 0,
            "whole_build_fallback": False,
            "fallback_details": {
                "count": 0,
                "whole_build_fallback": False,
                "whole_build_reason": None,
                "crates": [],
            },
            "error": None,
        }

    runs_ok = 0
    runs_failed = 0
    worker_walls: list[float] = []
    worker_cpus: list[float] = []
    fb_list: list[dict[str, Any]] = []
    st_list: list[dict[str, Any]] = []
    first_error: str | None = None

    for idx, w in enumerate(workers, start=1):
        combined_out = "\n".join(p for p in (w.get("stderr") or "", w.get("stdout") or "") if p)
        if is_forge:
            fb = parse_forge_fallbacks(combined_out)
            fb_list.append(fb)
            st_list.append(parse_forge_store_stats(combined_out))
            whole_fb = bool(fb.get("whole_build_fallback"))
        else:
            fb = {"count": 0, "whole_build_fallback": False, "whole_build_reason": None, "crates": []}
            whole_fb = False

        rc = w.get("returncode")
        timed_out = bool(w.get("timed_out"))
        ok = (rc == 0) and not timed_out and not whole_fb
        if ok:
            runs_ok += 1
            if w.get("wall_s") is not None:
                worker_walls.append(round(max(0.0, float(w["wall_s"])), 4))
            if w.get("utime_s") is not None and w.get("stime_s") is not None:
                w_cpu = max(0.0, float(w["utime_s"])) + max(0.0, float(w["stime_s"]))
                worker_cpus.append(round(w_cpu, 4))
            elif w.get("cpu_s") is not None:
                worker_cpus.append(round(max(0.0, float(w["cpu_s"])), 4))
        else:
            runs_failed += 1
            if first_error is None:
                prefix = f"wt-{idx}: " if len(workers) > 1 else ""
                if whole_fb:
                    first_error = (
                        f"{prefix}whole-build LLVM fallback: "
                        f"{fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                    )
                elif timed_out:
                    first_error = f"{prefix}{extract_error_snippet(combined_out) or 'timed out'}"
                else:
                    snippet = extract_error_snippet(combined_out)
                    first_error = f"{prefix}{snippet or f'exit code {rc}'}"

    merged_fb = merge_fallback_details(fb_list) if is_forge else {
        "count": 0,
        "whole_build_fallback": False,
        "whole_build_reason": None,
        "crates": [],
    }
    merged_st = merge_forge_store_stats(st_list) if is_forge else None
    all_ok = runs_failed == 0
    batch_wall = round(max(0.0, float(batch.get("wall_s", 0.0))), 4) if all_ok else None
    total_cpu = round(sum(worker_cpus), 4) if (all_ok and worker_cpus) else None

    return {
        "status": "ok" if all_ok else "failed",
        "parallel_workers": len(workers),
        "runs_total": len(workers),
        "runs_ok": runs_ok,
        "runs_failed": runs_failed,
        "wall_s": batch_wall,
        "wall_median_s": batch_wall,
        "worker_wall_s": worker_walls,
        "cpu_s": total_cpu,
        "cpu_median_s": total_cpu,
        "worker_cpu_s": worker_cpus,
        "peak_rss_bytes": rss_info.get("peak_rss_bytes"),
        "peak_concurrent_rustc": int(rss_info.get("peak_concurrent_rustc") or 0),
        "peak_concurrent_procs": int(rss_info.get("peak_concurrent_procs") or 0),
        "rss_samples": int(rss_info.get("rss_samples") or 0),
        "rss_sampler": rss_info.get("rss_sampler") or "none",
        "disk": disk,
        "store_stats": merged_st,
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
    """Run the 3-way multi-worktree parallel & first-edit benchmark suite (Issue #675).

    Scenarios (for ``cargo``, ``forge baseline``, ``forge head`` with isolated ``FORGE_HOME``):
      1. ``parallel-4wt-cold``: N fresh detached git worktrees built concurrently against an
         empty store (measures single-flight dedup, cold parallel wall/CPU, peak combined RSS,
         peak concurrent ``rustc``, store hit/copy/hardlink/clone breakdown, and combined disk).
      2. ``parallel-4wt-divergent-edits``: N distinct 1-line edits across the N worktrees built
         concurrently (measures heavy-crate memory scheduling and parallel incremental RAM/wall).
      3. ``second-checkout``: fresh detached git worktree restoring from the warm store.
      4. ``edit-first-after-worktree``: explicit 1st 1-line edit right after worktree restore
         (run 1 isolated, NEVER hidden behind a multi-run median).
      5. ``edit-second-after-worktree``: explicit 2nd 1-line edit right after run 1.
    """
    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
        }

    worktree_count = validate_worktree_count(int(worktree_count))
    cargo_cmd_args = list(cargo_args) if cargo_args else list(DEFAULT_WORKTREE_STRESS_CARGO_ARGS)
    sample_interval_s = max(0.01, float(sample_interval_s))

    base_env = clean_base_env()
    # Keep Cargo's real dev profile defaults (incremental = true) for realistic worktree edits.
    for var in ("CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"):
        base_env.pop(var, None)
    if not ensure_toolchain_installed(toolchain, base_env):
        return {
            "status": "skipped",
            "reason": f"toolchain {toolchain} is not installed and could not be installed",
        }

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
        edit_needle: str | None = None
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

    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    # Pre-fetch dependencies once outside all timed measurements so Cargo.lock is committed
    # into origin_repo and every detached git worktree builds completely offline/reproducibly.
    fetch_res = run_timed([cargo_bin, f"+{toolchain}", "fetch", "-q"], cwd=origin_repo, env=base_env, timeout=timeout)
    if fetch_res.get("returncode") != 0 or fetch_res.get("timed_out"):
        return {
            "status": "error",
            "error": (
                f"worktree-stress cargo fetch failed "
                f"(returncode={fetch_res.get('returncode')}, timed_out={fetch_res.get('timed_out')}): "
                + ((fetch_res.get("stderr") or fetch_res.get("stdout") or "").strip()[:300])
            ),
        }

    _init_local_git_repo(origin_repo)

    variants: list[tuple[str, list[str], Path | None]] = [
        ("cargo", [cargo_bin, f"+{toolchain}"], None),
        ("baseline", [str(baseline["forge_bin"]), f"+{toolchain}"], base_plugin),
        ("head", [str(head["forge_bin"]), f"+{toolchain}"], head_plugin),
    ]

    results: dict[str, Any] = {}
    for label, prefix_cmd, plugin in variants:
        is_forge = plugin is not None
        fhome: Path | None = None
        fstore: Path | None = None
        if is_forge:
            fhome = (suite_work / f"forge-home-{label}").resolve()
            fhome.mkdir(parents=True, exist_ok=True)
            os.chmod(fhome, 0o700)
            fstore = fhome / "store"

        def _make_env(tdir: Path) -> dict[str, str]:
            # Do NOT set CARGO_BUILD_BUILD_DIR: forge-tool::front::cold_target() treats
            # a set CARGO_BUILD_BUILD_DIR as non-cold, preventing workspace crates from
            # being stored and masking the first-edit-after-worktree spike.
            ve = dict(base_env)
            ve.pop("CARGO_BUILD_BUILD_DIR", None)
            ve["CARGO_TARGET_DIR"] = str(tdir)
            if is_forge and fhome is not None and fstore is not None and plugin is not None:
                ve["FORGE_HOME"] = str(fhome)
                ve["FORGE_STORE"] = str(fstore)
                ve["FORGE_BACKEND"] = str(plugin)
                ve["FORGE_NATIVE_CACHE"] = "1"
                ve["FORGE_VERBOSE"] = "1"
            return ve

        wt_dirs = [suite_work / f"wt-{label}-{i}" for i in range(1, worktree_count + 1)]
        tdirs = [suite_work / f"target-{label}-wt{i}" for i in range(1, worktree_count + 1)]
        wt_fresh = suite_work / f"wt-{label}-fresh"
        tdir_fresh = suite_work / f"target-{label}-fresh"

        sc_map: dict[str, dict[str, Any]] = {}
        try:
            for wt_d in wt_dirs:
                _add_detached_git_worktree(origin_repo, wt_d)

            # 1. parallel-4wt-cold: N fresh detached worktrees built concurrently (empty store)
            cold_specs = [
                {"cmd": prefix_cmd + cargo_cmd_args, "cwd": wt_d, "env": _make_env(t_d), "label": f"wt-{i}"}
                for i, (wt_d, t_d) in enumerate(zip(wt_dirs, tdirs), start=1)
            ]
            cold_batch = run_parallel_timed(cold_specs, timeout=timeout, sample_interval_s=sample_interval_s)
            cold_combined_paths = list(tdirs) + ([fhome] if fhome is not None else [])
            cold_disk = {
                "worktree_targets": [measure_disk_usage(t_d) for t_d in tdirs],
                "targets_combined": measure_disk_usage(tdirs),
                "forge_home": measure_disk_usage(fhome) if fhome is not None else None,
                "combined": measure_disk_usage(cold_combined_paths),
            }
            sc_cold = _summarize_worktree_batch(cold_batch, is_forge=is_forge, disk=cold_disk)
            sc_map["parallel-4wt-cold"] = sc_cold

            # 2. parallel-4wt-divergent-edits: N distinct 1-line edits built concurrently
            if sc_cold["status"] == "ok":
                for idx, wt_d in enumerate(wt_dirs, start=1):
                    _apply_worktree_stress_edit(
                        wt_d,
                        resolved_edit_rel,
                        orig_edit_text,
                        f"div-{label}-{idx}",
                        needle=edit_needle,
                    )
                div_specs = [
                    {"cmd": prefix_cmd + cargo_cmd_args, "cwd": wt_d, "env": _make_env(t_d), "label": f"wt-{i}"}
                    for i, (wt_d, t_d) in enumerate(zip(wt_dirs, tdirs), start=1)
                ]
                div_batch = run_parallel_timed(div_specs, timeout=timeout, sample_interval_s=sample_interval_s)
                div_combined_paths = list(tdirs) + ([fhome] if fhome is not None else [])
                div_disk = {
                    "worktree_targets": [measure_disk_usage(t_d) for t_d in tdirs],
                    "targets_combined": measure_disk_usage(tdirs),
                    "forge_home": measure_disk_usage(fhome) if fhome is not None else None,
                    "combined": measure_disk_usage(div_combined_paths),
                }
                sc_div = _summarize_worktree_batch(div_batch, is_forge=is_forge, disk=div_disk)
            else:
                sc_div = _skipped_worktree_scenario("skipped after parallel-4wt-cold failure")
            sc_map["parallel-4wt-divergent-edits"] = sc_div

            # Free parallel worktrees + their targets before fresh-worktree restore (keep FORGE_HOME warm).
            for wt_d in wt_dirs:
                _remove_git_worktree(origin_repo, wt_d)
            for t_d in tdirs:
                cleanup_directory(t_d)

            # 3. second-checkout: fresh detached worktree restoring from warm FORGE_HOME store
            if sc_cold["status"] == "ok":
                _add_detached_git_worktree(origin_repo, wt_fresh)
                fresh_spec = [
                    {"cmd": prefix_cmd + cargo_cmd_args, "cwd": wt_fresh, "env": _make_env(tdir_fresh), "label": "fresh"}
                ]
                sc2_batch = run_parallel_timed(fresh_spec, timeout=timeout, sample_interval_s=sample_interval_s)
                sc2_combined_paths = [tdir_fresh] + ([fhome] if fhome is not None else [])
                sc2_disk = {
                    "checkout_target": measure_disk_usage(tdir_fresh),
                    "forge_home": measure_disk_usage(fhome) if fhome is not None else None,
                    "combined": measure_disk_usage(sc2_combined_paths),
                }
                sc_second = _summarize_worktree_batch(sc2_batch, is_forge=is_forge, disk=sc2_disk)
            else:
                sc_second = _skipped_worktree_scenario("skipped after parallel-4wt-cold failure")
            sc_map["second-checkout"] = sc_second

            # 4. edit-first-after-worktree: EXPLICIT run 1 right after fresh worktree restore
            if sc_second["status"] == "ok":
                _apply_worktree_stress_edit(
                    wt_fresh,
                    resolved_edit_rel,
                    orig_edit_text,
                    f"wt-first-{label}",
                    needle=edit_needle,
                )
                e1_spec = [
                    {"cmd": prefix_cmd + cargo_cmd_args, "cwd": wt_fresh, "env": _make_env(tdir_fresh), "label": "edit-1"}
                ]
                e1_batch = run_parallel_timed(e1_spec, timeout=timeout, sample_interval_s=sample_interval_s)
                sc_e1 = _summarize_worktree_batch(e1_batch, is_forge=is_forge)
            else:
                sc_e1 = _skipped_worktree_scenario("skipped after second-checkout failure")
            sc_map["edit-first-after-worktree"] = sc_e1

            # 5. edit-second-after-worktree: EXPLICIT run 2 right after run 1
            if sc_e1["status"] == "ok":
                _apply_worktree_stress_edit(
                    wt_fresh,
                    resolved_edit_rel,
                    orig_edit_text,
                    f"wt-second-{label}",
                    needle=edit_needle,
                )
                e2_spec = [
                    {"cmd": prefix_cmd + cargo_cmd_args, "cwd": wt_fresh, "env": _make_env(tdir_fresh), "label": "edit-2"}
                ]
                e2_batch = run_parallel_timed(e2_spec, timeout=timeout, sample_interval_s=sample_interval_s)
                sc_e2 = _summarize_worktree_batch(e2_batch, is_forge=is_forge)
            else:
                sc_e2 = _skipped_worktree_scenario("skipped after edit-first-after-worktree failure")
            sc_map["edit-second-after-worktree"] = sc_e2
        finally:
            for wt_d in [*wt_dirs, wt_fresh]:
                _remove_git_worktree(origin_repo, wt_d)
            for t_d in [*tdirs, tdir_fresh]:
                cleanup_directory(t_d)
            if fhome is not None:
                cleanup_directory(fhome)

        all_fb_list: list[dict[str, Any]] = []
        fb_by_scenario: dict[str, dict[str, Any]] = {}
        first_err: str | None = None
        any_failed = False
        for sc_name in WORKTREE_STRESS_SCENARIOS:
            sc_sum = sc_map[sc_name]
            if is_forge:
                fb_det = sc_sum["fallback_details"]
                all_fb_list.append(fb_det)
                if fb_det.get("count", 0) > 0 or fb_det.get("whole_build_fallback"):
                    fb_by_scenario[sc_name] = fb_det
            if sc_sum["status"] == "failed":
                any_failed = True
                if first_err is None:
                    first_err = f"{sc_name}: {sc_sum.get('error') or 'failed'}"

        merged_fb = merge_fallback_details(all_fb_list) if is_forge else {
            "count": 0,
            "whole_build_fallback": False,
            "whole_build_reason": None,
            "crates": [],
        }
        if merged_fb.get("whole_build_fallback"):
            any_failed = True
            if first_err is None:
                first_err = (
                    f"whole-build LLVM fallback: "
                    f"{merged_fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                )

        e1_w = sc_map["edit-first-after-worktree"].get("wall_s")
        e2_w = sc_map["edit-second-after-worktree"].get("wall_s")
        first_vs_second_ratio = (
            round(float(e1_w) / float(e2_w), 3)
            if (
                sc_map["edit-first-after-worktree"]["status"] == "ok"
                and sc_map["edit-second-after-worktree"]["status"] == "ok"
                and e1_w is not None
                and e2_w is not None
                and float(e2_w) > 0.0
            )
            else None
        )

        results[label] = {
            "status": "failed" if any_failed else "ok",
            "scenarios": sc_map,
            "first_vs_second_edit_ratio": first_vs_second_ratio,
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

    overall_status = "ok"
    if any(results[k]["status"] != "ok" for k in ("cargo", "baseline", "head")):
        overall_status = "failed"

    return {
        "status": overall_status,
        "fixture": fixture_kind,
        "toolchain": toolchain,
        "scenarios": list(WORKTREE_STRESS_SCENARIOS),
        "config": {
            "worktree_count": worktree_count,
            "cargo_args": cargo_cmd_args,
            "edit_file": resolved_edit_rel,
            "rss_sample_ms": round(sample_interval_s * 1000.0, 2),
            "cargo_incremental": "profile-default",
        },
        "cargo": results["cargo"],
        "baseline": results["baseline"],
        "head": results["head"],
    }


# ---------------------------------------------------------------------------
# Suite 5: top500 (crates.io top N crates, sharded, resumable, rolling cleanup)
# ---------------------------------------------------------------------------


def fetch_top_crates(
    count: int,
    *,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch top-N crates by downloads from crates.io (with polite User-Agent & caching)."""
    if cache_path and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= count:
            return cached[:count]

    crates: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_page = 100
    pages = math.ceil(count / per_page) + 1  # small buffer for yanked/duplicate skips

    for page in range(1, pages + 1):
        if len(crates) >= count:
            break
        url = f"https://crates.io/api/v1/crates?sort=downloads&per_page={per_page}&page={page}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": CRATES_IO_USER_AGENT,
                "Accept": "application/json",
            },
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
            crates.append(
                {
                    "rank": len(crates) + 1,
                    "name": name,
                    "version": version,
                    "downloads": c.get("downloads", 0),
                }
            )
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
    host_compatible = [r for r in crate_rows if r.get("status") != "skipped_host"]
    skipped_host = total_tested - len(host_compatible)

    def _is_side_passed(side_data: dict[str, Any] | None) -> bool:
        if not side_data:
            return False
        return bool(side_data.get("passed")) and not bool(side_data.get("whole_build_fallback"))

    def _side_stats(side: str) -> dict[str, Any]:
        passed = [r for r in host_compatible if _is_side_passed(r.get(side))]
        failed = [r for r in host_compatible if not _is_side_passed(r.get(side))]
        total_fb = sum(int((r.get(side) or {}).get("fallbacks", 0)) for r in host_compatible)
        zero_fb = [r for r in passed if int((r.get(side) or {}).get("fallbacks", 0)) == 0]
        denom = len(host_compatible)
        return {
            "passed": len(passed),
            "failed": len(failed),
            "pass_rate_pct": round((len(passed) / denom) * 100.0, 2) if denom else 0.0,
            "zero_fallback_passed": len(zero_fb),
            "total_fallbacks": total_fb,
        }

    base_stats = _side_stats("baseline")
    head_stats = _side_stats("head")

    newly_fixed: list[dict[str, Any]] = []
    fallback_fixed: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []

    cargo_walls: list[float] = []
    base_walls: list[float] = []
    head_walls: list[float] = []
    speedups_vs_cargo: list[float] = []
    speedups_vs_base: list[float] = []

    for r in host_compatible:
        b = r.get("baseline") or {}
        h = r.get("head") or {}
        c = r.get("cargo") or {}
        b_pass = _is_side_passed(b)
        h_pass = _is_side_passed(h)
        b_fb = int(b.get("fallbacks", 0))
        h_fb = int(h.get("fallbacks", 0))

        if not b_pass and h_pass:
            newly_fixed.append({"name": r["name"], "version": r["version"], "rank": r.get("rank")})
        elif b_pass and h_pass and h_fb < b_fb:
            fallback_fixed.append(
                {
                    "name": r["name"],
                    "version": r["version"],
                    "rank": r.get("rank"),
                    "baseline_fallbacks": b_fb,
                    "head_fallbacks": h_fb,
                }
            )

        if b_pass and not h_pass:
            regressed.append(
                {
                    "name": r["name"],
                    "version": r["version"],
                    "rank": r.get("rank"),
                    "kind": "build_failed",
                    "error": h.get("error"),
                }
            )
        elif b_pass and h_pass and h_fb > b_fb:
            regressed.append(
                {
                    "name": r["name"],
                    "version": r["version"],
                    "rank": r.get("rank"),
                    "kind": "new_fallback",
                    "baseline_fallbacks": b_fb,
                    "head_fallbacks": h_fb,
                    "error": h.get("error"),
                }
            )

        cw = c.get("wall_s")
        bw = b.get("wall_s")
        hw = h.get("wall_s")
        if b_pass and h_pass and cw and bw and hw and cw > 0 and bw > 0 and hw > 0:
            cargo_walls.append(float(cw))
            base_walls.append(float(bw))
            head_walls.append(float(hw))
            speedups_vs_cargo.append(float(cw) / float(hw))
            speedups_vs_base.append(float(bw) / float(hw))

    agg_speedup_cargo = round(sum(cargo_walls) / sum(head_walls), 3) if head_walls else None
    agg_speedup_base = round(sum(base_walls) / sum(head_walls), 3) if head_walls else None
    med_speedup_cargo = round(statistics.median(speedups_vs_cargo), 3) if speedups_vs_cargo else None
    med_speedup_base = round(statistics.median(speedups_vs_base), 3) if speedups_vs_base else None

    return {
        "total_tested": total_tested,
        "host_compatible": len(host_compatible),
        "skipped_host": skipped_host,
        "baseline": base_stats,
        "head": head_stats,
        "newly_fixed": newly_fixed,
        "fallback_fixed": fallback_fixed,
        "regressed": regressed,
        "common_passed_count": len(head_walls),
        "cargo_total_wall_s": round(sum(cargo_walls), 3),
        "baseline_total_wall_s": round(sum(base_walls), 3),
        "head_total_wall_s": round(sum(head_walls), 3),
        "aggregate_speedup_vs_cargo": agg_speedup_cargo,
        "aggregate_speedup_vs_baseline": agg_speedup_base,
        "median_speedup_vs_cargo": med_speedup_cargo,
        "median_speedup_vs_baseline": med_speedup_base,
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
    base_plugin = resolve_plugin_for_tc(baseline, toolchain)
    head_plugin = resolve_plugin_for_tc(head, toolchain)
    if not base_plugin or not head_plugin:
        return {
            "status": "skipped",
            "reason": f"missing Forge plugin for toolchain {toolchain}",
            "crates": [],
            "summary": aggregate_top500_results([]),
        }

    all_crates = fetch_top_crates(top_n, cache_path=cache_path)
    selected = shard_items(all_crates, shard[0], shard[1]) if shard else all_crates

    # Load resume checkpoint if present.
    resumed: dict[tuple[str, str], dict[str, Any]] = {}
    if resume_path and resume_path.is_file():
        for line in resume_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "name" in rec and "version" in rec:
                    resumed[(rec["name"], rec["version"])] = rec
            except json.JSONDecodeError:
                continue

    top_work = work_dir / "suite-top500"
    top_work.mkdir(parents=True, exist_ok=True)
    # Shared CARGO_HOME download cache isolated inside workdir so 500 crates never touch ~/.cargo.
    cargo_home = top_work / "cargo-home"
    cargo_home.mkdir(parents=True, exist_ok=True)

    base_env = clean_base_env({"CARGO_HOME": str(cargo_home)})
    cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        cargo_bin = shutil.which("cargo", path=base_env["PATH"]) or "cargo"

    rows: list[dict[str, Any]] = []
    budget_exhausted = False
    if resume_path:
        resume_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(selected):
        name = item["name"]
        version = item["version"]
        key = (name, version)
        if key in resumed:
            rows.append(resumed[key])
            continue

        if time_budget_s and time_budget_s > 0:
            elapsed = time.monotonic() - suite_start
            # Reserve worst-case single-crate headroom (2 untimed fetch/lock + 3 timed builds)
            # so the shard always flushes its JSON report before the CI job timeout.
            if elapsed >= time_budget_s or (rows and elapsed + 5 * crate_timeout > time_budget_s):
                budget_exhausted = True
                break

        safe_dir_name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{name}-{version}")
        crate_dir = top_work / "harness" / safe_dir_name
        try:
            crate_dir.mkdir(parents=True, exist_ok=True)
            (crate_dir / "src").mkdir(exist_ok=True)
            (crate_dir / "Cargo.toml").write_text(
                f'[package]\nname = "forge_bench_harness"\nversion = "0.1.0"\nedition = "2021"\n\n'
                f'[dependencies]\n"{name}" = "={version}"\n\n'
                f'[workspace]\n',
                encoding="utf-8",
            )
            (crate_dir / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")

            # 0. Untimed dependency resolution + download so cargo's compile timer is unbiased.
            pre_lock = run_timed(
                [cargo_bin, f"+{toolchain}", "generate-lockfile"],
                cwd=crate_dir,
                env=base_env,
                timeout=crate_timeout,
            )
            if pre_lock["returncode"] == 0:
                run_timed(
                    [cargo_bin, f"+{toolchain}", "fetch"],
                    cwd=crate_dir,
                    env=base_env,
                    timeout=crate_timeout,
                )

            # 1. Cargo host oracle first (compile only, lockfile + crates already fetched).
            c_target = crate_dir / "target-cargo"
            c_env = dict(
                base_env,
                CARGO_TARGET_DIR=str(c_target),
                CARGO_BUILD_BUILD_DIR=str(crate_dir / "build-cargo"),
            )
            c_res = run_timed([cargo_bin, f"+{toolchain}", "build", "--release"], cwd=crate_dir, env=c_env, timeout=crate_timeout)
            cleanup_directory(c_target)

            if c_res["returncode"] != 0:
                rec: dict[str, Any] = {
                    "rank": item.get("rank"),
                    "name": name,
                    "version": version,
                    "status": "skipped_host",
                    "cargo": {
                        "passed": False,
                        "wall_s": round(c_res["wall_s"], 4),
                        "timed_out": c_res["timed_out"],
                        "error": extract_error_snippet(c_res["stderr"] or c_res["stdout"]),
                    },
                    "baseline": None,
                    "head": None,
                }
            else:
                rec = {
                    "rank": item.get("rank"),
                    "name": name,
                    "version": version,
                    "status": "tested",
                    "cargo": {
                        "passed": True,
                        "wall_s": round(c_res["wall_s"], 4),
                        "timed_out": False,
                        "error": None,
                    },
                }
                # Alternate baseline vs head execution order per crate index to cancel thermal/load drift.
                sides = (
                    (("baseline", baseline, base_plugin), ("head", head, head_plugin))
                    if (idx % 2 == 0)
                    else (("head", head, head_plugin), ("baseline", baseline, base_plugin))
                )
                for side, bundle, plugin in sides:
                    s_target = crate_dir / f"target-{side}"
                    s_home = crate_dir / f"forge-home-{side}"
                    s_store = crate_dir / f"forge-store-{side}"
                    s_home.mkdir(parents=True, exist_ok=True)
                    os.chmod(s_home, 0o700)
                    s_env = dict(
                        base_env,
                        CARGO_TARGET_DIR=str(s_target),
                        CARGO_BUILD_BUILD_DIR=str(crate_dir / f"build-{side}"),
                        FORGE_HOME=str(s_home),
                        FORGE_STORE=str(s_store),
                        FORGE_BACKEND=str(plugin),
                    )
                    s_res = run_timed(
                        [str(bundle["forge_bin"]), f"+{toolchain}", "build", "--release"],
                        cwd=crate_dir,
                        env=s_env,
                        timeout=crate_timeout,
                    )
                    fb = parse_forge_fallbacks(s_res["stderr"])
                    whole_fb = bool(fb.get("whole_build_fallback"))
                    passed = (s_res["returncode"] == 0) and not whole_fb
                    err_txt = None
                    if s_res["returncode"] != 0:
                        err_txt = extract_error_snippet(s_res["stderr"] or s_res["stdout"])
                    elif whole_fb:
                        err_txt = f"whole-build LLVM fallback: {fb.get('whole_build_reason') or 'compiling everything with LLVM'}"
                    elif fb["count"] > 0:
                        err_txt = "; ".join(f"{c['crate']}: {c['reason']}" for c in fb["crates"][:4]) or fb.get("whole_build_reason")
                    rec[side] = {
                        "passed": passed,
                        "whole_build_fallback": whole_fb,
                        "wall_s": round(s_res["wall_s"], 4),
                        "timed_out": s_res["timed_out"],
                        "fallbacks": fb["count"],
                        "fallback_crates": [c["crate"] for c in fb["crates"]],
                        "error": err_txt,
                    }
                    # Rolling cleanup immediately after each backend measurement.
                    cleanup_directory(s_target)
                    cleanup_directory(s_store)
                    cleanup_directory(s_home)

            rows.append(rec)
            if resume_path:
                with open(resume_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
        finally:
            # Rolling cleanup of entire per-crate harness + any leftover target/store dirs.
            cleanup_directory(crate_dir)

    return {
        "status": "ok",
        "toolchain": toolchain,
        "top_n": top_n,
        "shard": f"{shard[0]}/{shard[1]}" if shard else None,
        "budget_exhausted": budget_exhausted,
        "planned_crates": len(selected),
        "completed_crates": len(rows),
        "crates": rows,
        "summary": aggregate_top500_results(rows),
    }


# ---------------------------------------------------------------------------
# Regression analysis, merging, and Markdown report generation
# ---------------------------------------------------------------------------


def pct_delta(head_val: float | int | None, base_val: float | int | None) -> float | None:
    if head_val is None or base_val is None or base_val == 0:
        return None
    return ((float(head_val) - float(base_val)) / float(base_val)) * 100.0


def _side_build_ok(side: dict[str, Any] | None) -> bool:
    """Return True iff a cargo/forge variant build succeeded without whole-build LLVM fallback."""
    return bool(side) and side.get("status") == "ok" and not side.get("whole_build_fallback")


def _side_status_label(side: dict[str, Any] | None) -> str:
    if not side:
        return "failed"
    if side.get("whole_build_fallback"):
        return "whole_build_fallback"
    return str(side.get("status") or "failed")


def _has_blocking_regressions(regressions: list[dict[str, Any]] | None) -> bool:
    return any(r.get("severity") not in ("external_failure", "noise", "info") for r in (regressions or []))


def _resolve_precision_thresholds(
    report: dict[str, Any],
    max_regression_pct: float,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> tuple[float, float, float]:
    max_reg = validate_max_regression_pct(max_regression_pct)
    cfg = report.get("config") or {}
    if max_ir_regression_pct is None:
        raw_ir = cfg.get("max_ir_regression_pct", DEFAULT_MAX_IR_REGRESSION_PCT)
        max_ir_regression_pct = validate_max_regression_pct(float(raw_ir))
    else:
        max_ir_regression_pct = validate_max_regression_pct(max_ir_regression_pct)
    # If caller explicitly requests a tighter overall threshold (e.g. --max-regression 1.0), respect it.
    effective_ir = min(max_reg, max_ir_regression_pct)

    if abs_noise_floor_s is None:
        raw_floor_ms = cfg.get("abs_noise_floor_ms", DEFAULT_ABS_NOISE_FLOOR_MS)
        floor_s = validate_noise_floor_ms(float(raw_floor_ms)) / 1000.0
    else:
        floor_s = validate_noise_floor_ms(float(abs_noise_floor_s) * 1000.0) / 1000.0
    return max_reg, effective_ir, floor_s


def analyze_report_findings(
    report: dict[str, Any],
    max_regression_pct: float,
    *,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect all suites and return ``(regressions, noisy_deltas)``.

    - ``regressions`` holds real blocking regressions, failures, and external failures.
    - ``noisy_deltas`` holds informational timing deltas that exceeded ``max_regression_pct``
      but were filtered out by the absolute noise floor, CPU-time steal filtering, or
      statistical insignificance.
    """
    max_regression_pct, ir_threshold, noise_floor_s = _resolve_precision_thresholds(
        report,
        max_regression_pct,
        max_ir_regression_pct=max_ir_regression_pct,
        abs_noise_floor_s=abs_noise_floor_s,
    )
    regressions: list[dict[str, Any]] = []
    noisy_deltas: list[dict[str, Any]] = []

    target_blocks: dict[str, dict[str, Any]] = {}
    if report.get("targets"):
        for tgt, block in report["targets"].items():
            target_blocks[tgt] = block.get("suites", {})
    else:
        tgt = (report.get("host") or {}).get("target", "default")
        target_blocks[tgt] = report.get("suites", {})

    def _check_deterministic(
        target: str,
        suite: str,
        metric: str,
        base_val: float | int | None,
        head_val: float | int | None,
        *,
        threshold: float = max_regression_pct,
        kind_note: str | None = None,
    ) -> None:
        d = pct_delta(head_val, base_val)
        if d is not None and d > threshold:
            suffix = f" ({kind_note})" if kind_note else ""
            regressions.append(
                {
                    "target": target,
                    "suite": suite,
                    "metric": metric,
                    "baseline": base_val,
                    "head": head_val,
                    "delta_pct": round(d, 2),
                    "severity": "regression",
                    "detail": f"+{d:.2f}% exceeds {threshold:.1f}% threshold{suffix}",
                }
            )

    def _check_timing(
        target: str,
        suite: str,
        metric: str,
        base_val: float | int | None,
        head_val: float | int | None,
        *,
        base_samples: list[float] | None = None,
        head_samples: list[float] | None = None,
        extra_note: str | None = None,
    ) -> None:
        if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
            cmp = compare_timing_samples(
                base_samples,
                head_samples,
                max_regression_pct=max_regression_pct,
                abs_noise_floor_s=noise_floor_s,
            )
            if not cmp or not cmp["above_threshold"]:
                return
            d = cmp["delta_pct"]
            if cmp["is_regression"]:
                stat_parts: list[str] = []
                if cmp.get("mwu_p") is not None:
                    stat_parts.append(f"MWU p={cmp['mwu_p']:.4f}")
                if cmp.get("wilcoxon_p") is not None:
                    stat_parts.append(f"Wilcoxon p={cmp['wilcoxon_p']:.4f}")
                if cmp.get("total_pairs"):
                    stat_parts.append(f"{cmp['slower_rounds']}/{cmp['total_pairs']} rounds slower")
                if extra_note:
                    stat_parts.append(extra_note)
                stat_str = f" ({', '.join(stat_parts)})" if stat_parts else ""
                regressions.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": metric,
                        "baseline": cmp["base_median_s"],
                        "head": cmp["head_median_s"],
                        "delta_pct": d,
                        "severity": "regression",
                        "detail": f"+{d:.2f}% exceeds {max_regression_pct:.1f}% threshold{stat_str}",
                        "stats": cmp,
                    }
                )
            else:
                reason = cmp.get("filter_reason") or "filtered as statistically insignificant"
                if extra_note:
                    reason = f"{reason}; {extra_note}"
                noisy_deltas.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": metric,
                        "baseline": cmp["base_median_s"],
                        "head": cmp["head_median_s"],
                        "delta_pct": d,
                        "severity": "noise",
                        "detail": reason,
                        "stats": cmp,
                    }
                )
            return

        d = pct_delta(head_val, base_val)
        if d is not None and d > max_regression_pct:
            abs_delta_s = float(head_val) - float(base_val)
            if noise_floor_s > 0.0 and abs_delta_s < noise_floor_s:
                reason = f"abs delta +{abs_delta_s * 1000:.2f} ms < {noise_floor_s * 1000:.1f} ms noise floor"
                if extra_note:
                    reason = f"{reason}; {extra_note}"
                noisy_deltas.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": metric,
                        "baseline": base_val,
                        "head": head_val,
                        "delta_pct": round(d, 2),
                        "severity": "noise",
                        "detail": reason,
                    }
                )
            else:
                suffix = f" ({extra_note})" if extra_note else ""
                regressions.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": metric,
                        "baseline": base_val,
                        "head": head_val,
                        "delta_pct": round(d, 2),
                        "severity": "regression",
                        "detail": f"+{d:.2f}% exceeds {max_regression_pct:.1f}% threshold{suffix}",
                    }
                )

    def _check_compute_runtime(
        target: str,
        suite: str,
        metric_prefix: str,
        b: dict[str, Any],
        h: dict[str, Any],
    ) -> None:
        """Check single-threaded compute runtime: deterministic Ir + CPU time (preferred) or wall time."""
        b_ir = b.get("cachegrind_ir")
        h_ir = h.get("cachegrind_ir")
        ir_note: str | None = None
        if b_ir is not None and h_ir is not None and b_ir > 0:
            ir_d = pct_delta(h_ir, b_ir)
            if ir_d is not None:
                ir_note = f"Ir {ir_d:+.2f}%"
            ir_metric = f"{metric_prefix}instructions (Ir)" if metric_prefix else "instructions (Ir)"
            _check_deterministic(
                target,
                suite,
                ir_metric,
                b_ir,
                h_ir,
                threshold=ir_threshold,
                kind_note="deterministic Cachegrind Ir",
            )
        elif b_ir is not None and b_ir > 0 and h_ir is None:
            h_cg_err = str(h.get("cachegrind_error") or "")
            if "timeout" in h_cg_err.lower():
                ir_metric = f"{metric_prefix}instructions (Ir)" if metric_prefix else "instructions (Ir)"
                regressions.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": ir_metric,
                        "baseline": b_ir,
                        "head": "timeout",
                        "delta_pct": None,
                        "severity": "regression",
                        "detail": f"head timed out under Cachegrind while baseline completed ({h_cg_err})",
                    }
                )

        b_cpu = b.get("runtime_cpu_median_s")
        h_cpu = h.get("runtime_cpu_median_s")
        use_cpu = (
            b_cpu is not None
            and h_cpu is not None
            and float(b_cpu) > 0.0
            and float(h_cpu) > 0.0
        )
        if use_cpu:
            cpu_metric = f"{metric_prefix}runtime (CPU)" if metric_prefix else "runtime (CPU)"
            _check_timing(
                target,
                suite,
                cpu_metric,
                b_cpu,
                h_cpu,
                base_samples=b.get("runtime_cpu_samples_s"),
                head_samples=h.get("runtime_cpu_samples_s"),
                extra_note=ir_note,
            )
            # If wall time jumped over threshold while CPU stayed within threshold, surface it as noise.
            wall_d = pct_delta(h.get("runtime_median_s"), b.get("runtime_median_s"))
            cpu_d = pct_delta(h_cpu, b_cpu)
            if (
                wall_d is not None
                and wall_d > max_regression_pct
                and cpu_d is not None
                and cpu_d <= max_regression_pct
            ):
                wall_metric = f"{metric_prefix}runtime (wall)" if metric_prefix else "runtime (wall)"
                reason = f"CPU time delta {cpu_d:+.2f}% within {max_regression_pct:.1f}% threshold (wall jitter / VM CPU steal)"
                if ir_note:
                    reason = f"{reason}; {ir_note}"
                noisy_deltas.append(
                    {
                        "target": target,
                        "suite": suite,
                        "metric": wall_metric,
                        "baseline": b.get("runtime_median_s"),
                        "head": h.get("runtime_median_s"),
                        "delta_pct": round(wall_d, 2),
                        "severity": "noise",
                        "detail": reason,
                    }
                )
        else:
            rt_metric = f"{metric_prefix}runtime" if metric_prefix else "runtime"
            _check_timing(
                target,
                suite,
                rt_metric,
                b.get("runtime_median_s"),
                h.get("runtime_median_s"),
                base_samples=b.get("runtime_samples_s"),
                head_samples=h.get("runtime_samples_s"),
                extra_note=ir_note,
            )

    for target, suites in target_blocks.items():
        # Suite-level unexpected harness errors
        for sname, sdata in suites.items():
            if isinstance(sdata, dict) and sdata.get("status") == "error":
                regressions.append(
                    {
                        "target": target,
                        "suite": sname,
                        "metric": "suite execution",
                        "baseline": "ok",
                        "head": "error",
                        "delta_pct": None,
                        "severity": "failure",
                        "detail": sdata.get("error") or "unexpected suite error",
                    }
                )

        # 1. programs
        prog = suites.get("programs")
        if prog and prog.get("status") not in ("skipped", "error"):
            for row in prog.get("programs", []):
                name = row["name"]
                c = row.get("cargo") or {}
                b = row.get("baseline") or {}
                h = row.get("head") or {}
                c_ok = bool(c.get("compiled"))
                b_ok = bool(b.get("compiled"))
                h_ok = bool(h.get("compiled"))
                if not h_ok:
                    if b_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "programs",
                                "metric": f"{name} compile",
                                "baseline": "ok",
                                "head": "failed",
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": h.get("error") or "compile failed",
                            }
                        )
                    elif c_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "programs",
                                "metric": f"{name} compile",
                                "baseline": "failed",
                                "head": "failed",
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": f"head compile failed (cargo succeeded): {h.get('error') or 'compile failed'}",
                            }
                        )
                    else:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "programs",
                                "metric": f"{name} compile (cargo + head failed)",
                                "baseline": "failed",
                                "head": "failed",
                                "delta_pct": None,
                                "severity": "external_failure",
                                "detail": f"cargo + head failed: {h.get('error') or c.get('error') or 'compile failed'}",
                            }
                        )
                if b_ok and h_ok:
                    if b.get("output_matches_cargo") and not h.get("output_matches_cargo"):
                        regressions.append(
                            {
                                "target": target,
                                "suite": "programs",
                                "metric": f"{name} stdout",
                                "baseline": "identical",
                                "head": "mismatch",
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": h.get("runtime_error") or "stdout differs from cargo",
                            }
                        )
                    if b.get("runtime_error") is None and h.get("runtime_error") is None:
                        _check_compute_runtime(target, "programs", f"{name} ", b, h)
                    _check_timing(target, "programs", f"{name} compile time", b.get("compile_wall_s"), h.get("compile_wall_s"))
                    _check_deterministic(target, "programs", f"{name} binary size", b.get("binary_size_bytes"), h.get("binary_size_bytes"))

        # 1.5. kernels (20 O3 crypto/hash/SIMD/inflate/auto-vec)
        kernels = suites.get("kernels")
        if kernels and kernels.get("status") not in ("skipped", "error"):
            kbuild = kernels.get("build") or {}
            cb = kbuild.get("cargo") or {}
            bb = kbuild.get("baseline") or {}
            hb = kbuild.get("head") or {}
            c_ok = _side_build_ok(cb)
            b_ok = _side_build_ok(bb)
            h_ok = _side_build_ok(hb)
            if kbuild and not h_ok:
                head_st = _side_status_label(hb)
                base_st = _side_status_label(bb)
                if b_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "kernels",
                            "metric": "build",
                            "baseline": "ok",
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": hb.get("error") or "kernels build failed",
                        }
                    )
                elif c_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "kernels",
                            "metric": "build",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": f"head build failed (cargo succeeded): {hb.get('error') or 'kernels build failed'}",
                        }
                    )
                else:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "kernels",
                            "metric": "build (cargo + head failed)",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "external_failure",
                            "detail": f"cargo + head failed: {hb.get('error') or cb.get('error') or 'kernels build failed'}",
                        }
                    )

            # Hard-fail on ANY LLVM fallback in kernels (0 fallbacks required).
            h_fb = int(hb.get("fallbacks", 0))
            if h_fb > 0 or bool(hb.get("whole_build_fallback")):
                regressions.append(
                    {
                        "target": target,
                        "suite": "kernels",
                        "metric": "LLVM fallbacks",
                        "baseline": int(bb.get("fallbacks", 0)),
                        "head": h_fb,
                        "delta_pct": None,
                        "severity": "failure",
                        "detail": f"kernels requires 0 LLVM fallbacks (head had {h_fb})",
                    }
                )

            if b_ok and h_ok:
                _check_deterministic(
                    target,
                    "kernels",
                    "binary size",
                    bb.get("binary_size_bytes"),
                    hb.get("binary_size_bytes"),
                )

            recorded_kernel_failure = False
            build_allows_run = (not kbuild) or h_ok
            base_allows_run = (not kbuild) or b_ok
            for row in kernels.get("kernels", []):
                kname = row["name"]
                ck_v = row.get("cargo") or {}
                bk_v = row.get("baseline") or {}
                hk_v = row.get("head") or {}
                if build_allows_run and hk_v.get("error"):
                    recorded_kernel_failure = True
                    regressions.append(
                        {
                            "target": target,
                            "suite": "kernels",
                            "metric": f"{kname} run",
                            "baseline": "ok" if not bk_v.get("error") else "error",
                            "head": "error",
                            "delta_pct": None,
                            "severity": "external_failure" if ck_v.get("error") else "failure",
                            "detail": str(hk_v.get("error")),
                        }
                    )
                    continue
                if build_allows_run and hk_v.get("error") is None and ck_v.get("error") is None:
                    h_ck_match = hk_v.get("checksum_matches_cargo")
                    if h_ck_match is None and ck_v.get("checksum") is not None and hk_v.get("checksum") is not None:
                        h_ck_match = hk_v.get("checksum") == ck_v.get("checksum")
                    if h_ck_match is False:
                        recorded_kernel_failure = True
                        regressions.append(
                            {
                                "target": target,
                                "suite": "kernels",
                                "metric": f"{kname} checksum",
                                "baseline": bk_v.get("checksum") or ("identical" if bk_v.get("checksum_matches_cargo") else "mismatch"),
                                "head": hk_v.get("checksum") or "mismatch",
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": f"checksum mismatch vs cargo ({hk_v.get('checksum')} != {ck_v.get('checksum')})",
                            }
                        )
                if base_allows_run and build_allows_run and bk_v.get("error") is None and hk_v.get("error") is None:
                    _check_timing(
                        target,
                        "kernels",
                        f"{kname} runtime",
                        bk_v.get("median_s"),
                        hk_v.get("median_s"),
                        base_samples=bk_v.get("samples_s"),
                        head_samples=hk_v.get("samples_s"),
                    )

            if build_allows_run and kernels.get("all_checksums_identical") is False and not recorded_kernel_failure:
                regressions.append(
                    {
                        "target": target,
                        "suite": "kernels",
                        "metric": "checksums",
                        "baseline": "identical",
                        "head": "mismatch",
                        "delta_pct": None,
                        "severity": "failure",
                        "detail": (
                            f"checksum verification failed "
                            f"({kernels.get('checksum_identical_count')}/{kernels.get('kernel_count')} identical)"
                        ),
                    }
                )

        # 2. Cargo projects
        for pname in CARGO_PROJECT_SUITES:
            sdata = suites.get(pname)
            if not sdata or sdata.get("status") in ("skipped", "error"):
                continue
            c = sdata.get("cargo") or {}
            b = sdata.get("baseline") or {}
            h = sdata.get("head") or {}
            c_ok = _side_build_ok(c)
            b_ok = _side_build_ok(b)
            h_ok = _side_build_ok(h)
            if not h_ok:
                head_st = _side_status_label(h)
                base_st = _side_status_label(b)
                if b_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": pname,
                            "metric": "build",
                            "baseline": "ok",
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": h.get("error") or "build failed",
                        }
                    )
                elif c_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": pname,
                            "metric": "build",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": f"head build failed (cargo succeeded): {h.get('error') or 'build failed'}",
                        }
                    )
                else:
                    regressions.append(
                        {
                            "target": target,
                            "suite": pname,
                            "metric": "build (cargo + head failed)",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "external_failure",
                            "detail": f"cargo + head failed (upstream/env issue): {h.get('error') or c.get('error') or 'build failed'}",
                        }
                    )
            http = sdata.get("http") or {}
            if http.get("status") == "failed":
                regressions.append({
                    "target": target, "suite": pname, "metric": "HTTP benchmark",
                    "baseline": None, "head": "failed", "severity": "failure",
                    "delta_pct": None, "detail": http["reason"],
                })
            if h_ok and c_ok and h.get("output_matches_cargo") is False:
                regressions.append(
                    {
                        "target": target,
                        "suite": pname,
                        "metric": "stdout parity",
                        "baseline": "identical" if b.get("output_matches_cargo") else "mismatch",
                        "head": "mismatch",
                        "delta_pct": None,
                        "severity": "failure",
                        "detail": h.get("runtime_error") or "stdout differs from cargo",
                    }
                )
            if b_ok and h_ok:
                if int(h.get("fallbacks", 0)) > int(b.get("fallbacks", 0)):
                    regressions.append(
                        {
                            "target": target,
                            "suite": pname,
                            "metric": "LLVM fallbacks",
                            "baseline": int(b.get("fallbacks", 0)),
                            "head": int(h.get("fallbacks", 0)),
                            "delta_pct": None,
                            "severity": "regression",
                            "detail": f"fallbacks increased {b.get('fallbacks', 0)} -> {h.get('fallbacks', 0)}",
                        }
                    )
                _check_timing(target, pname, "cold build", b.get("cold_wall_s"), h.get("cold_wall_s"))
                _check_timing(target, pname, "warm rebuild", b.get("warm_wall_s"), h.get("warm_wall_s"))
                if b.get("runtime_error") is None and h.get("runtime_error") is None:
                    _check_compute_runtime(target, pname, "", b, h)
                _check_deterministic(target, pname, "binary size", b.get("binary_size_bytes"), h.get("binary_size_bytes"))

        # 2.5. shopify (wasm32-wasip1)
        shopify = suites.get("shopify")
        if shopify and shopify.get("status") not in ("skipped", "error"):
            size_lim = SHOPIFY_SIZE_LIMIT
            instr_lim = SHOPIFY_INSTR_LIMIT
            for row in shopify.get("profiles", []):
                prof_name = row["profile"]
                c = row.get("cargo") or {}
                b = row.get("baseline") or {}
                h = row.get("head") or {}
                c_ok = _side_build_ok(c)
                b_ok = _side_build_ok(b)
                h_ok = _side_build_ok(h)
                if not h_ok:
                    head_st = _side_status_label(h)
                    base_st = _side_status_label(b)
                    if b_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} build",
                                "baseline": "ok",
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": h.get("error") or "shopify wasm build/run failed",
                            }
                        )
                    elif c_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} build",
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": f"head failed (cargo succeeded): {h.get('error') or 'shopify wasm build/run failed'}",
                            }
                        )
                    else:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} build (cargo + head failed)",
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "external_failure",
                                "detail": f"cargo + head failed (upstream/env issue): {h.get('error') or c.get('error') or 'shopify wasm build/run failed'}",
                            }
                        )
                if h_ok and c_ok and h.get("output_matches_cargo") is False:
                    head_mismatches = [
                        m.get("detail")
                        for m in row.get("json_mismatches", [])
                        if isinstance(m, dict) and m.get("variant") == "head" and m.get("detail")
                    ]
                    regressions.append(
                        {
                            "target": target,
                            "suite": "shopify",
                            "metric": f"{prof_name} JSON stdout",
                            "baseline": "identical" if b.get("output_matches_cargo") else "mismatch",
                            "head": "mismatch",
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": "; ".join(head_mismatches) or "JSON stdout differs from cargo",
                        }
                    )
                if h_ok:
                    h_wasm_sz = h.get("wasm_size_bytes")
                    if h_wasm_sz is not None and int(h_wasm_sz) > size_lim:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} wasm size limit",
                                "baseline": f"<= {size_lim}",
                                "head": int(h_wasm_sz),
                                "delta_pct": round(((int(h_wasm_sz) - size_lim) / size_lim) * 100.0, 2) if size_lim > 0 else None,
                                "severity": "failure",
                                "detail": (
                                    f"wasm size {int(h_wasm_sz):,} B exceeds Shopify "
                                    f"{size_lim // 1024} KB limit ({size_lim:,} B)"
                                ),
                            }
                        )
                    h_exec_200 = h.get("exec_200")
                    if h_exec_200 is not None and int(h_exec_200) > instr_lim:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} exec 200L limit",
                                "baseline": f"<= {instr_lim:,}",
                                "head": int(h_exec_200),
                                "delta_pct": round(((int(h_exec_200) - instr_lim) / instr_lim) * 100.0, 2) if instr_lim > 0 else None,
                                "severity": "failure",
                                "detail": (
                                    f"exec 200L {int(h_exec_200):,} exceeds Shopify "
                                    f"{instr_lim:,} instruction limit"
                                ),
                            }
                        )
                if b_ok and h_ok:
                    if int(h.get("fallbacks", 0)) > int(b.get("fallbacks", 0)):
                        regressions.append(
                            {
                                "target": target,
                                "suite": "shopify",
                                "metric": f"{prof_name} LLVM fallbacks",
                                "baseline": int(b.get("fallbacks", 0)),
                                "head": int(h.get("fallbacks", 0)),
                                "delta_pct": None,
                                "severity": "regression",
                                "detail": f"fallbacks increased {b.get('fallbacks', 0)} -> {h.get('fallbacks', 0)}",
                            }
                        )
                    _check_deterministic(
                        target,
                        "shopify",
                        f"{prof_name} wasm size",
                        b.get("wasm_size_bytes"),
                        h.get("wasm_size_bytes"),
                        threshold=ir_threshold,
                        kind_note="deterministic Wasm size",
                    )
                    _check_deterministic(
                        target,
                        "shopify",
                        f"{prof_name} static instrs",
                        b.get("static_instrs"),
                        h.get("static_instrs"),
                        threshold=ir_threshold,
                        kind_note="deterministic Wasm static instructions",
                    )
                    _check_deterministic(
                        target,
                        "shopify",
                        f"{prof_name} exec 3L",
                        b.get("exec_3"),
                        h.get("exec_3"),
                        threshold=ir_threshold,
                        kind_note="deterministic Wasm fuel",
                    )
                    _check_deterministic(
                        target,
                        "shopify",
                        f"{prof_name} exec 50L",
                        b.get("exec_50"),
                        h.get("exec_50"),
                        threshold=ir_threshold,
                        kind_note="deterministic Wasm fuel",
                    )
                    _check_deterministic(
                        target,
                        "shopify",
                        f"{prof_name} exec 200L",
                        b.get("exec_200"),
                        h.get("exec_200"),
                        threshold=ir_threshold,
                        kind_note="deterministic Wasm fuel",
                    )
                    _check_timing(
                        target, "shopify", f"{prof_name} clean build", b.get("clean_wall_s"), h.get("clean_wall_s")
                    )
                    _check_timing(
                        target, "shopify", f"{prof_name} incr build", b.get("incr_wall_s"), h.get("incr_wall_s")
                    )

        # 3.5. poquelin (real-world multi-crate workflow suite)
        poq = suites.get("poquelin")
        if poq and poq.get("status") not in ("skipped", "error"):
            c = poq.get("cargo") or {}
            b = poq.get("baseline") or {}
            h = poq.get("head") or {}
            c_scs = c.get("scenarios") or {}
            b_scs = b.get("scenarios") or {}
            h_scs = h.get("scenarios") or {}
            recorded_sc_failure = False

            for sc_name in POQUELIN_SCENARIOS:
                c_sc = c_scs.get(sc_name) or {}
                b_sc = b_scs.get(sc_name) or {}
                h_sc = h_scs.get(sc_name) or {}
                if not h_sc and not b_sc and not c_sc:
                    continue
                c_sc_ok = _side_build_ok(c_sc)
                b_sc_ok = _side_build_ok(b_sc)
                h_sc_ok = _side_build_ok(h_sc)
                if h_sc and not h_sc_ok:
                    # Skip cascading skipped scenarios once cold-build failure is already flagged.
                    if h_sc.get("status") == "skipped" and recorded_sc_failure:
                        continue
                    recorded_sc_failure = True
                    head_st = _side_status_label(h_sc)
                    base_st = _side_status_label(b_sc)
                    if b_sc_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "poquelin",
                                "metric": sc_name,
                                "baseline": "ok",
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": h_sc.get("error") or f"poquelin {sc_name} failed",
                            }
                        )
                    elif c_sc_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "poquelin",
                                "metric": sc_name,
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": f"head {sc_name} failed (cargo succeeded): {h_sc.get('error') or 'failed'}",
                            }
                        )
                    else:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "poquelin",
                                "metric": f"{sc_name} (cargo + head failed)",
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "external_failure",
                                "detail": f"cargo + head failed: {h_sc.get('error') or c_sc.get('error') or 'failed'}",
                            }
                        )
                if b_sc_ok and h_sc_ok:
                    _check_timing(
                        target,
                        "poquelin",
                        f"{sc_name} (wall)",
                        b_sc.get("wall_median_s"),
                        h_sc.get("wall_median_s"),
                        base_samples=b_sc.get("wall_samples_s"),
                        head_samples=h_sc.get("wall_samples_s"),
                    )

            c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
            if not h_ok and not recorded_sc_failure:
                head_st = _side_status_label(h)
                base_st = _side_status_label(b)
                if b_ok or c_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "poquelin",
                            "metric": "build",
                            "baseline": "ok" if b_ok else base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": h.get("error") or "poquelin build failed",
                        }
                    )
                else:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "poquelin",
                            "metric": "build (cargo + head failed)",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "external_failure",
                            "detail": f"cargo + head failed: {h.get('error') or c.get('error') or 'failed'}",
                        }
                    )

            if b_ok and h_ok:
                if int(h.get("fallbacks", 0)) > int(b.get("fallbacks", 0)):
                    regressions.append(
                        {
                            "target": target,
                            "suite": "poquelin",
                            "metric": "LLVM fallbacks",
                            "baseline": int(b.get("fallbacks", 0)),
                            "head": int(h.get("fallbacks", 0)),
                            "delta_pct": None,
                            "severity": "regression",
                            "detail": f"fallbacks increased {b.get('fallbacks', 0)} -> {h.get('fallbacks', 0)}",
                        }
                    )
                b_rel_ok = _side_build_ok(b_scs.get("release"))
                h_rel_ok = _side_build_ok(h_scs.get("release"))
                if b_rel_ok and h_rel_ok:
                    b_bins = b.get("release_binaries") or {}
                    h_bins = h.get("release_binaries") or {}
                    for bin_name in POQUELIN_RELEASE_BINARIES:
                        _check_deterministic(
                            target,
                            "poquelin",
                            f"{bin_name} binary size",
                            (b_bins.get(bin_name) or {}).get("binary_size_bytes"),
                            (h_bins.get(bin_name) or {}).get("binary_size_bytes"),
                        )

        # 3.6. worktree-stress (multi-worktree parallel & first-edit suite)
        wts = suites.get("worktree-stress")
        if wts and wts.get("status") not in ("skipped", "error"):
            c = wts.get("cargo") or {}
            b = wts.get("baseline") or {}
            h = wts.get("head") or {}
            c_scs = c.get("scenarios") or {}
            b_scs = b.get("scenarios") or {}
            h_scs = h.get("scenarios") or {}
            recorded_wts_failure = False

            wts_wall_pct = max(max_regression_pct, WORKTREE_STRESS_WALL_REGRESSION_PCT)
            wts_wall_floor_s = max(noise_floor_s, WORKTREE_STRESS_WALL_NOISE_FLOOR_S)
            wts_rss_pct = max(max_regression_pct, WORKTREE_STRESS_RSS_REGRESSION_PCT)

            def _check_wts_wall(sc_metric: str, b_val: float | int | None, h_val: float | int | None) -> None:
                d = pct_delta(h_val, b_val)
                if d is None or d <= max_regression_pct:
                    return
                abs_delta_s = float(h_val) - float(b_val)
                if d > wts_wall_pct and abs_delta_s >= wts_wall_floor_s:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": sc_metric,
                            "baseline": b_val,
                            "head": h_val,
                            "delta_pct": round(d, 2),
                            "severity": "regression",
                            "detail": (
                                f"+{d:.2f}% exceeds {wts_wall_pct:.1f}% single-sample threshold "
                                f"(+{abs_delta_s:.3f}s)"
                            ),
                        }
                    )
                else:
                    noisy_deltas.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": sc_metric,
                            "baseline": b_val,
                            "head": h_val,
                            "delta_pct": round(d, 2),
                            "severity": "noise",
                            "detail": (
                                f"single-sample wall jitter (+{d:.2f}%, +{abs_delta_s * 1000:.1f} ms; "
                                f"threshold >{wts_wall_pct:.1f}% and >={wts_wall_floor_s * 1000:.0f} ms)"
                            ),
                        }
                    )

            def _check_resource_bytes(
                sc_metric: str,
                b_val: int | None,
                h_val: int | None,
                *,
                pct_threshold: float = max_regression_pct,
                floor_bytes: int = DEFAULT_RESOURCE_REGRESSION_FLOOR_BYTES,
                single_sample_noisy: bool = False,
            ) -> None:
                if b_val is None or h_val is None:
                    return
                diff = int(h_val) - int(b_val)
                if diff < DEFAULT_RESOURCE_REGRESSION_FLOOR_BYTES:
                    return
                d = pct_delta(h_val, b_val)
                if d is None or d <= max_regression_pct:
                    return
                if diff >= floor_bytes and d > pct_threshold:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": sc_metric,
                            "baseline": int(b_val),
                            "head": int(h_val),
                            "delta_pct": round(d, 2),
                            "severity": "regression",
                            "detail": (
                                f"{sc_metric} increased {format_bytes(b_val)} -> {format_bytes(h_val)} "
                                f"({d:+.1f}% > +{pct_threshold:.1f}%)"
                            ),
                        }
                    )
                elif single_sample_noisy:
                    noisy_deltas.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": sc_metric,
                            "baseline": int(b_val),
                            "head": int(h_val),
                            "delta_pct": round(d, 2),
                            "severity": "noise",
                            "detail": (
                                f"single-sample {sc_metric} jitter {format_bytes(b_val)} -> {format_bytes(h_val)} "
                                f"({d:+.1f}%; threshold >+{pct_threshold:.1f}% and >={format_bytes(floor_bytes)})"
                            ),
                        }
                    )

            for sc_name in WORKTREE_STRESS_SCENARIOS:
                c_sc = c_scs.get(sc_name) or {}
                b_sc = b_scs.get(sc_name) or {}
                h_sc = h_scs.get(sc_name) or {}
                if not h_sc and not b_sc and not c_sc:
                    continue
                c_sc_ok = _side_build_ok(c_sc)
                b_sc_ok = _side_build_ok(b_sc)
                h_sc_ok = _side_build_ok(h_sc)
                if h_sc and not h_sc_ok:
                    if h_sc.get("status") == "skipped" and recorded_wts_failure:
                        continue
                    recorded_wts_failure = True
                    head_st = _side_status_label(h_sc)
                    base_st = _side_status_label(b_sc)
                    if b_sc_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "worktree-stress",
                                "metric": sc_name,
                                "baseline": "ok",
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": h_sc.get("error") or f"worktree-stress {sc_name} failed",
                            }
                        )
                    elif c_sc_ok:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "worktree-stress",
                                "metric": sc_name,
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "failure",
                                "detail": f"head {sc_name} failed (cargo succeeded): {h_sc.get('error') or 'failed'}",
                            }
                        )
                    else:
                        regressions.append(
                            {
                                "target": target,
                                "suite": "worktree-stress",
                                "metric": f"{sc_name} (cargo + head failed)",
                                "baseline": base_st,
                                "head": head_st,
                                "delta_pct": None,
                                "severity": "external_failure",
                                "detail": f"cargo + head failed: {h_sc.get('error') or c_sc.get('error') or 'failed'}",
                            }
                        )
                if b_sc_ok and h_sc_ok:
                    _check_wts_wall(
                        f"{sc_name} (wall)",
                        b_sc.get("wall_s") if b_sc.get("wall_s") is not None else b_sc.get("wall_median_s"),
                        h_sc.get("wall_s") if h_sc.get("wall_s") is not None else h_sc.get("wall_median_s"),
                    )
                    if sc_name in ("parallel-4wt-cold", "parallel-4wt-divergent-edits"):
                        _check_resource_bytes(
                            f"{sc_name} (peak RSS)",
                            b_sc.get("peak_rss_bytes"),
                            h_sc.get("peak_rss_bytes"),
                            pct_threshold=wts_rss_pct,
                            floor_bytes=WORKTREE_STRESS_RSS_FLOOR_BYTES,
                            single_sample_noisy=True,
                        )
                    if sc_name in ("parallel-4wt-cold", "parallel-4wt-divergent-edits", "second-checkout"):
                        b_alloc = ((b_sc.get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                        h_alloc = ((h_sc.get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                        _check_resource_bytes(f"{sc_name} (combined disk)", b_alloc, h_alloc)

            c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
            if not h_ok and not recorded_wts_failure:
                head_st = _side_status_label(h)
                base_st = _side_status_label(b)
                if b_ok or c_ok:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": "build",
                            "baseline": "ok" if b_ok else base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "failure",
                            "detail": h.get("error") or "worktree-stress build failed",
                        }
                    )
                else:
                    regressions.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": "build (cargo + head failed)",
                            "baseline": base_st,
                            "head": head_st,
                            "delta_pct": None,
                            "severity": "external_failure",
                            "detail": f"cargo + head failed: {h.get('error') or c.get('error') or 'failed'}",
                        }
                    )

            if b_ok and h_ok:
                if int(h.get("fallbacks", 0)) > int(b.get("fallbacks", 0)):
                    regressions.append(
                        {
                            "target": target,
                            "suite": "worktree-stress",
                            "metric": "LLVM fallbacks",
                            "baseline": int(b.get("fallbacks", 0)),
                            "head": int(h.get("fallbacks", 0)),
                            "delta_pct": None,
                            "severity": "regression",
                            "detail": f"fallbacks increased {b.get('fallbacks', 0)} -> {h.get('fallbacks', 0)}",
                        }
                    )

        # 4. top500
        top = suites.get("top500")
        if top and top.get("status") not in ("skipped", "error"):
            summary = top.get("summary") or aggregate_top500_results(top.get("crates", []))
            for reg in summary.get("regressed", []):
                regressions.append(
                    {
                        "target": target,
                        "suite": "top500",
                        "metric": f"{reg['name']} {reg['version']}",
                        "baseline": "pass",
                        "head": reg.get("kind"),
                        "delta_pct": None,
                        "severity": "failure" if reg.get("kind") == "build_failed" else "regression",
                        "detail": reg.get("error") or reg.get("kind"),
                    }
                )
            _check_timing(
                target,
                "top500",
                "aggregate build time",
                summary.get("baseline_total_wall_s"),
                summary.get("head_total_wall_s"),
            )

    return regressions, noisy_deltas


def analyze_regressions(
    report: dict[str, Any],
    max_regression_pct: float,
    *,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
) -> list[dict[str, Any]]:
    """Inspect all suites (single- or multi-target) and collect regressions vs baseline."""
    regressions, _ = analyze_report_findings(
        report,
        max_regression_pct,
        max_ir_regression_pct=max_ir_regression_pct,
        abs_noise_floor_s=abs_noise_floor_s,
    )
    return regressions


def discover_merge_files(specs: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in specs:
        for part in raw.split(","):
            p_str = part.strip()
            if not p_str:
                continue
            p = Path(p_str)
            if p.is_dir():
                matches = sorted(p.rglob("*.json"))
            elif p.is_file():
                matches = [p]
            else:
                matches = sorted(Path(m) for m in glob.glob(p_str, recursive=True) if Path(m).is_file())
            for m in matches:
                resolved = m.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(resolved)
    return files


def merge_reports(
    paths: list[Path],
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    *,
    max_ir_regression_pct: float | None = None,
    abs_noise_floor_s: float | None = None,
    expected_stage2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge multiple JSON outputs from parallel CI shards/jobs into one unified report."""
    max_regression_pct = validate_max_regression_pct(max_regression_pct)
    loaded: list[dict[str, Any]] = []
    for p in paths:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and ("suites" in obj or "targets" in obj):
                loaded.append(obj)
        except (OSError, json.JSONDecodeError):
            continue
    if not loaded:
        raise ValueError("no valid benchmark JSON reports found to merge")

    refs = loaded[0].get("refs", {})
    config = dict(loaded[0].get("config", {}))
    config["max_regression_pct"] = max_regression_pct
    if max_ir_regression_pct is not None:
        config["max_ir_regression_pct"] = validate_max_regression_pct(max_ir_regression_pct)
    if abs_noise_floor_s is not None:
        config["abs_noise_floor_ms"] = validate_noise_floor_ms(abs_noise_floor_s * 1000.0)
    merged_compare: list[str] = []
    merged_compare_tools: dict[str, dict[str, Any]] = {}
    merged_precision_tools: dict[str, dict[str, Any]] = {}
    targets: dict[str, dict[str, Any]] = {}

    def _merge_compare_tools(dst: dict[str, dict[str, Any]], src: dict[str, Any] | None) -> None:
        if not isinstance(src, dict):
            return
        for tool_name, info in src.items():
            if not isinstance(info, dict):
                continue
            prev = dst.get(tool_name)
            if prev is None:
                dst[tool_name] = dict(info)
            elif not prev.get("available") and info.get("available"):
                dst[tool_name] = dict(info)
            elif not prev.get("version") and info.get("version"):
                updated = dict(prev)
                updated.update({k: v for k, v in info.items() if v is not None})
                dst[tool_name] = updated

    def _ingest_target(
        target_name: str,
        host_info: dict[str, Any],
        suites_map: dict[str, Any],
        target_compare_tools: dict[str, Any] | None = None,
        target_precision_tools: dict[str, Any] | None = None,
    ) -> None:
        entry = targets.setdefault(target_name, {"host": host_info, "suites": {}})
        if not entry["host"] and host_info:
            entry["host"] = host_info
        if isinstance(target_compare_tools, dict) and target_compare_tools:
            t_tools = entry.setdefault("comparison_tools", {})
            _merge_compare_tools(t_tools, target_compare_tools)
        if isinstance(target_precision_tools, dict) and target_precision_tools:
            p_tools = entry.setdefault("precision_tools", {})
            _merge_compare_tools(p_tools, target_precision_tools)
        for sname, sdata in suites_map.items():
            if sname == "top500" and sname in entry["suites"]:
                existing = entry["suites"][sname]
                merged_map: dict[tuple[str, str], dict[str, Any]] = {}
                for row in existing.get("crates", []):
                    merged_map[(row["name"], row["version"])] = row
                for row in sdata.get("crates", []):
                    key = (row["name"], row["version"])
                    if key not in merged_map or merged_map[key].get("status") == "skipped_host":
                        merged_map[key] = row
                merged_crates = sorted(
                    merged_map.values(),
                    key=lambda r: (r.get("rank") if r.get("rank") is not None else 10**9, r["name"]),
                )
                shards = sorted(
                    set(
                        (existing.get("shards") or ([existing["shard"]] if existing.get("shard") else []))
                        + (sdata.get("shards") or ([sdata["shard"]] if sdata.get("shard") else []))
                    )
                )
                entry["suites"]["top500"] = {
                    "status": "ok" if (existing.get("status") == "ok" or sdata.get("status") == "ok") else sdata.get("status"),
                    "toolchain": existing.get("toolchain") or sdata.get("toolchain"),
                    "top_n": max(int(existing.get("top_n") or 0), int(sdata.get("top_n") or 0)) or len(merged_crates),
                    "shards": shards,
                    "budget_exhausted": bool(existing.get("budget_exhausted") or sdata.get("budget_exhausted")),
                    "crates": merged_crates,
                    "summary": aggregate_top500_results(merged_crates),
                }
            elif sname == "shopify" and sname in entry["suites"]:
                existing = entry["suites"][sname]
                merged_profs: dict[str, dict[str, Any]] = {}
                for row in existing.get("profiles", []):
                    if isinstance(row, dict) and "profile" in row:
                        merged_profs[row["profile"]] = row
                for row in sdata.get("profiles", []):
                    if isinstance(row, dict) and "profile" in row:
                        merged_profs[row["profile"]] = row
                prof_list = list(merged_profs.values())
                merged_st = "ok"
                if any(r.get("status") == "failed" for r in prof_list):
                    merged_st = "failed"
                elif any(r.get("status") == "output_mismatch" for r in prof_list):
                    merged_st = "output_mismatch"
                elif not prof_list:
                    merged_st = sdata.get("status") or existing.get("status") or "skipped"
                entry["suites"]["shopify"] = {
                    **existing,
                    **sdata,
                    "status": merged_st,
                    "profiles": prof_list,
                }
            else:
                if sname == "top500":
                    crates = sorted(
                        sdata.get("crates", []),
                        key=lambda r: (r.get("rank") if r.get("rank") is not None else 10**9, r["name"]),
                    )
                    sdata = dict(sdata)
                    sdata["crates"] = crates
                    sdata["summary"] = aggregate_top500_results(crates)
                    if sdata.get("shard") and "shards" not in sdata:
                        sdata["shards"] = [sdata["shard"]]
                entry["suites"][sname] = sdata

    for rep in loaded:
        if expected_stage2 is not None:
            # CI merges raw, single-host reports. Check every shard against
            # build-job outputs before coalescing hosts or taking the first refs.
            host = rep.get("host") or {}
            expected = expected_stage2.get(host.get("target"))
            if (
                not expected or rep.get("targets") or host.get("stage2_pgo") != expected
                or any(rep["refs"][role]["sha"] != expected[role]["sha"] for role in ("baseline", "head"))
            ):
                raise ValueError("benchmark results disagree with Stage 2 PGO build provenance")
        if not refs.get("baseline") and rep.get("refs", {}).get("baseline"):
            refs["baseline"] = rep["refs"]["baseline"]
        if not refs.get("head") and rep.get("refs", {}).get("head"):
            refs["head"] = rep["refs"]["head"]
        rep_cfg = rep.get("config") or {}
        for cmp_name in rep_cfg.get("compare") or []:
            if cmp_name in ALL_COMPARE_COMPILERS and cmp_name not in merged_compare:
                merged_compare.append(cmp_name)
        rep_cmp_tools = rep_cfg.get("comparison_tools")
        _merge_compare_tools(merged_compare_tools, rep_cmp_tools)
        rep_prec_tools = rep_cfg.get("precision_tools")
        _merge_compare_tools(merged_precision_tools, rep_prec_tools)
        if rep.get("targets"):
            for tgt, tblock in rep["targets"].items():
                t_tools = tblock.get("comparison_tools") or rep_cmp_tools
                p_tools = tblock.get("precision_tools") or rep_prec_tools
                _merge_compare_tools(merged_compare_tools, tblock.get("comparison_tools"))
                _merge_compare_tools(merged_precision_tools, tblock.get("precision_tools"))
                _ingest_target(tgt, tblock.get("host", {}), tblock.get("suites", {}), t_tools, p_tools)
        else:
            host_info = rep.get("host", {})
            tgt = host_info.get("target") or "default"
            _ingest_target(tgt, host_info, rep.get("suites", {}), rep_cmp_tools, rep_prec_tools)

    if merged_compare:
        config["compare"] = merged_compare
    if merged_compare_tools:
        config["comparison_tools"] = merged_compare_tools
    if merged_precision_tools:
        config["precision_tools"] = merged_precision_tools

    combined: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "merged_from": len(loaded),
        "refs": refs,
        "config": config,
        "targets": targets,
    }
    if len(targets) == 1:
        sole_target = next(iter(targets.values()))
        combined["host"] = sole_target["host"]
        combined["suites"] = sole_target["suites"]
    eff_max_reg, _, eff_floor_s = _resolve_precision_thresholds(
        combined,
        max_regression_pct,
        max_ir_regression_pct=max_ir_regression_pct,
        abs_noise_floor_s=abs_noise_floor_s,
    )
    for tblock in targets.values():
        tsuites = tblock.get("suites") or {}
        prog = tsuites.get("programs")
        if isinstance(prog, dict):
            for row in prog.get("programs", []):
                ps = _compute_pair_stats(
                    row.get("baseline"),
                    row.get("head"),
                    prefix="runtime_",
                    max_regression_pct=eff_max_reg,
                    abs_noise_floor_s=eff_floor_s,
                )
                if ps:
                    row["runtime_stats"] = ps
        kern = tsuites.get("kernels")
        if isinstance(kern, dict):
            for row in kern.get("kernels", []):
                bk = row.get("baseline") or {}
                hk = row.get("head") or {}
                if bk.get("samples_s") and hk.get("samples_s"):
                    kcmp = compare_timing_samples(
                        bk["samples_s"],
                        hk["samples_s"],
                        max_regression_pct=eff_max_reg,
                        abs_noise_floor_s=eff_floor_s,
                    )
                    if kcmp:
                        row["runtime_stats"] = {"wall": kcmp}
        for pname in CARGO_PROJECT_SUITES:
            sd = tsuites.get(pname)
            if isinstance(sd, dict):
                ps = _compute_pair_stats(
                    sd.get("baseline"),
                    sd.get("head"),
                    prefix="runtime_",
                    max_regression_pct=eff_max_reg,
                    abs_noise_floor_s=eff_floor_s,
                )
                if ps:
                    sd["runtime_stats"] = ps
    regs, noisy = analyze_report_findings(
        combined,
        max_regression_pct,
        max_ir_regression_pct=max_ir_regression_pct,
        abs_noise_floor_s=abs_noise_floor_s,
    )
    combined["regressions"] = regs
    if noisy:
        combined["noisy_deltas"] = noisy
    return combined


def _fmt_sec(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "-"
    if v < 0.1:
        return f"{v * 1000:.1f} ms"
    return f"{v:.{decimals}f} s"


def _fmt_ir_compact(v: int | None) -> str:
    if v is None:
        return "-"
    if v >= 1_000_000_000:
        return f"{v / 1_000_000_000:.2f}B"
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return str(v)


def _fmt_delta(head_v: float | int | None, base_v: float | int | None, threshold: float) -> str:
    d = pct_delta(head_v, base_v)
    if d is None:
        return "-"
    flag = " :warning:" if d > threshold else ""
    return f"{d:+.1f}%{flag}"


def _fmt_timing_delta(
    head_v: float | None,
    base_v: float | None,
    threshold: float,
    *,
    base_samples: list[float] | None = None,
    head_samples: list[float] | None = None,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> str:
    """Format a timing percentage delta, marking filtered noise with ``(~)`` instead of ``:warning:``."""
    if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
        cmp = compare_timing_samples(
            base_samples,
            head_samples,
            max_regression_pct=threshold,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        if not cmp or cmp["delta_pct"] is None:
            return "-"
        d = cmp["delta_pct"]
        if cmp["is_regression"]:
            return f"{d:+.1f}% :warning:"
        if cmp["above_threshold"]:
            return f"{d:+.1f}% (~)"
        return f"{d:+.1f}%"

    d = pct_delta(head_v, base_v)
    if d is None:
        return "-"
    if d > threshold:
        abs_delta_s = float(head_v) - float(base_v)
        if abs_noise_floor_s > 0.0 and abs_delta_s < abs_noise_floor_s:
            return f"{d:+.1f}% (~)"
        return f"{d:+.1f}% :warning:"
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
    """Return True iff the timing pair triggers the regression gate."""
    if base_samples and head_samples and len(base_samples) >= 3 and len(head_samples) >= 3:
        cmp = compare_timing_samples(
            base_samples,
            head_samples,
            max_regression_pct=threshold,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        return bool(cmp and cmp["is_regression"])
    d = pct_delta(head_v, base_v)
    if d is None or d <= threshold:
        return False
    abs_delta_s = float(head_v) - float(base_v)
    return not (abs_noise_floor_s > 0.0 and abs_delta_s < abs_noise_floor_s)


def _fmt_wall_runtime_delta(
    b: dict[str, Any],
    h: dict[str, Any],
    threshold: float,
    *,
    abs_noise_floor_s: float = DEFAULT_ABS_NOISE_FLOOR_MS / 1000.0,
) -> str:
    """Format wall-clock runtime delta, aligning ``:warning:`` vs ``(~)`` with the CPU gate when CPU governs."""
    b_cpu = b.get("runtime_cpu_median_s")
    h_cpu = h.get("runtime_cpu_median_s")
    use_cpu = (
        b_cpu is not None
        and h_cpu is not None
        and float(b_cpu) > 0.0
        and float(h_cpu) > 0.0
    )
    if not use_cpu:
        return _fmt_timing_delta(
            h.get("runtime_median_s"),
            b.get("runtime_median_s"),
            threshold,
            base_samples=b.get("runtime_samples_s"),
            head_samples=h.get("runtime_samples_s"),
            abs_noise_floor_s=abs_noise_floor_s,
        )
    bw = b.get("runtime_samples_s")
    hw = h.get("runtime_samples_s")
    if bw and hw and len(bw) >= 3 and len(hw) >= 3:
        cmp = compare_timing_samples(
            bw,
            hw,
            max_regression_pct=threshold,
            abs_noise_floor_s=abs_noise_floor_s,
        )
        d = cmp["delta_pct"] if cmp else None
    else:
        d = pct_delta(h.get("runtime_median_s"), b.get("runtime_median_s"))
    if d is None:
        return "-"
    if d > threshold:
        cpu_is_reg = _is_timing_regression(
            b_cpu,
            h_cpu,
            threshold,
            base_samples=b.get("runtime_cpu_samples_s"),
            head_samples=h.get("runtime_cpu_samples_s"),
            abs_noise_floor_s=abs_noise_floor_s,
        )
        return f"{d:+.1f}% :warning:" if cpu_is_reg else f"{d:+.1f}% (~)"
    return f"{d:+.1f}%"


def _fmt_speedup(ref_v: float | None, val: float | None) -> str:
    if ref_v is None or val is None or val <= 0:
        return "-"
    return f"{ref_v / val:.2f}x"


def _cap_markdown_bytes(md: str, max_bytes: int = MAX_MARKDOWN_BYTES) -> str:
    """Cap rendered Markdown to <= max_bytes UTF-8, truncating cleanly at a line boundary."""
    encoded = md.encode("utf-8")
    if len(encoded) <= max_bytes:
        return md
    notice = (
        "\n\n---\n"
        f"_Report truncated at {max_bytes // 1024} KiB to stay within GitHub Actions step summary limits. "
        "Download the `benchmark-report` artifact (`combined.json`) for complete results._\n"
    )
    notice_bytes = len(notice.encode("utf-8"))
    budget = max(0, max_bytes - notice_bytes)
    if budget == 0:
        return notice.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    kept_lines: list[str] = []
    used = 0
    for line in md.splitlines(keepends=True):
        b = len(line.encode("utf-8"))
        if used + b > budget:
            break
        kept_lines.append(line)
        used += b
    result = "".join(kept_lines).rstrip() + notice
    # Final safety guard in case of edge cases.
    if len(result.encode("utf-8")) > max_bytes:
        result = result.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    return result


def _fmt_md_status(side: dict[str, Any] | None) -> str:
    if not side:
        return "-"
    if side.get("whole_build_fallback"):
        return "**failed** (whole-build fallback)"
    st = str(side.get("status") or "unknown")
    if st == "ok":
        return "ok"
    return f"**{escape_md_cell(st)}**"


def _fmt_build_wall(side: dict[str, Any] | None, ok: bool) -> str:
    wall = (side or {}).get("cold_wall_s")
    if ok:
        return _fmt_sec(wall)
    if (side or {}).get("status") == "skipped":
        return "skipped"
    if wall is not None:
        return f"failed ({_fmt_sec(wall)})"
    return "failed"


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
    if med is None:
        return "-"
    suffix = " (!)" if entry.get("output_matches_cargo") is False else ""
    return f"{_fmt_sec(med, 3)}{suffix}"


def _fmt_compare_prog_compile(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "-"
    if entry.get("status") == "skipped":
        return "skipped"
    if not entry.get("compiled"):
        return "failed"
    return _fmt_sec(entry.get("compile_wall_s"))


def _fmt_compare_tools_line(tools: dict[str, Any] | None) -> str | None:
    if not isinstance(tools, dict) or not tools:
        return None
    parts: list[str] = []
    clif = tools.get("cranelift")
    if isinstance(clif, dict):
        comp = escape_md_cell(clif.get("component") or "rustc-codegen-cranelift-preview", max_len=80)
        tc = clif.get("toolchain")
        ver = clif.get("version")
        detail = f"`{comp}`"
        if ver:
            detail += f" (`{escape_md_cell(ver, max_len=80)}`)"
        elif tc:
            detail += f" on `{escape_md_cell(tc, max_len=64)}`"
        if clif.get("available") is False:
            detail += " - unavailable"
        parts.append(f"Cranelift ({detail})")
    blz = tools.get("blaze")
    if isinstance(blz, dict):
        ver = blz.get("version")
        mode = blz.get("mode")
        if ver:
            detail = f"`{escape_md_cell(ver, max_len=100)}`"
            if mode:
                detail += f", {escape_md_cell(mode, max_len=32)}"
        else:
            detail = "unavailable"
        if blz.get("available") is False and ver:
            detail += " - unavailable"
        parts.append(f"Blaze ({detail})")
    return ", ".join(parts) if parts else None


def _fmt_precision_tools_line(
    cfg: dict[str, Any] | None,
    ir_threshold: float,
    noise_floor_s: float,
) -> str | None:
    if not isinstance(cfg, dict):
        return None
    p_tools = cfg.get("precision_tools")
    if not isinstance(p_tools, dict) or not p_tools:
        return None
    parts: list[str] = ["interleaved A/B timing + `wait4` CPU time"]
    parts.append(f"noise floor `{noise_floor_s * 1000:.1f} ms`")
    cg = p_tools.get("cachegrind")
    if isinstance(cg, dict):
        if cg.get("available"):
            ver = escape_md_cell(cg.get("version") or "valgrind", max_len=64)
            parts.append(f"Cachegrind `Ir` (`{ver}`, threshold `{ir_threshold:.1f}%`)")
        elif cg.get("reason"):
            parts.append(f"Cachegrind `Ir` unavailable ({escape_md_cell(cg.get('reason'), max_len=80)})")
    return ", ".join(parts)


def render_markdown(report: dict[str, Any], *, max_bytes: int = MAX_MARKDOWN_BYTES) -> str:
    """Render a unified Markdown summary for single-target or multi-target merged reports."""
    refs = report.get("refs") or {}
    base_meta = refs.get("baseline") or {}
    head_meta = refs.get("head") or {}
    base_label = escape_md_cell(base_meta.get("label") or base_meta.get("ref") or "baseline", max_len=80)
    head_label = escape_md_cell(head_meta.get("label") or head_meta.get("ref") or "HEAD", max_len=80)
    base_sha = escape_md_cell((base_meta.get("sha") or base_meta.get("git_sha") or "?")[:10], max_len=20)
    head_sha = escape_md_cell((head_meta.get("sha") or head_meta.get("git_sha") or "?")[:10], max_len=20)
    cfg = report.get("config") or {}
    raw_max_reg = float(cfg.get("max_regression_pct", DEFAULT_MAX_REGRESSION_PCT))
    max_reg, ir_threshold, noise_floor_s = _resolve_precision_thresholds(report, raw_max_reg)
    regressions = report.get("regressions")
    noisy_deltas = report.get("noisy_deltas")
    if regressions is None:
        regressions, computed_noisy = analyze_report_findings(report, max_reg)
        if noisy_deltas is None:
            noisy_deltas = computed_noisy
    elif noisy_deltas is None:
        _, noisy_deltas = analyze_report_findings(report, max_reg)
    real_regressions = [r for r in regressions if r.get("severity") not in ("external_failure", "noise", "info")]
    external_failures = [r for r in regressions if r.get("severity") == "external_failure"]
    noisy_list = [r for r in (noisy_deltas or []) if isinstance(r, dict)]

    lines: list[str] = [
        "# Forge Benchmark Report",
        "",
        f"- **Baseline:** `forge {base_label}` (`{base_sha}`)",
        f"- **Head:** `forge {head_label}` (`{head_sha}`)",
        f"- **Regression threshold:** `{max_reg:.1f}%`",
        f"- **Generated:** `{escape_md_cell(report.get('generated_at', ''), max_len=64)}`",
    ]
    cmp_tools_line = _fmt_compare_tools_line(cfg.get("comparison_tools"))
    if cmp_tools_line:
        lines.append(f"- **Comparison compilers (informational):** {cmp_tools_line}")
    prec_line = _fmt_precision_tools_line(cfg, ir_threshold, noise_floor_s)
    if prec_line:
        lines.append(f"- **Precision metrics:** {prec_line}")
    noise_note = f" ({len(noisy_list)} noisy timing delta(s) filtered)" if noisy_list else ""
    if real_regressions:
        ext_note = f" (+ {len(external_failures)} external/env failure(s))" if external_failures else ""
        lines.append(f"- **Status:** :warning: **{len(real_regressions)} regression(s) / failure(s) detected**{ext_note}{noise_note}")
    elif external_failures:
        lines.append(
            f"- **Status:** :information_source: **No Forge regressions above threshold** "
            f"({len(external_failures)} external/env failure(s) where `cargo` also failed){noise_note}"
        )
    else:
        lines.append(f"- **Status:** :white_check_mark: **No regressions above threshold**{noise_note}")
    lines.append("")

    hosts = [t.get("host") or {} for t in (report.get("targets") or {}).values()] or [report.get("host") or {}]
    for host in hosts:
        if not host.get("stage2_pgo"):
            continue
        lines.extend([
            f"## Stage 2 PGO · {fmt_md_code(host['target'])}", "",
            "| Revision | Source | File | SHA-256 |", "|---|---|---|---|",
        ])
        for role in ("baseline", "head"):
            proof = host["stage2_pgo"][role]
            for filename, digest in proof["sha256"].items():
                lines.append(
                    f"| {role} {fmt_md_code(proof['sha'][:12])} | {fmt_md_code(proof['source'])} "
                    f"| {fmt_md_code(filename)} | {fmt_md_code(digest)} |"
                )
        lines.append("")
        for role, proof in host["stage2_pgo"].items():
            for tc, matches in proof.get("pgo_matches", {}).items():
                counts = ", ".join(fmt_md_code(match) for match in matches)
                lines.append(f"- {fmt_md_code(role)} {fmt_md_code(tc)} PGO matches (functions) {counts}")
        lines.append("")

    if real_regressions:
        lines.append("## Regressions & Failures")
        lines.append("")
        lines.append("| Target | Suite | Metric | Baseline | Head | Delta | Detail |")
        lines.append("|---|---|---|---|---|---:|---|")
        for r in real_regressions:
            d_str = f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "-"
            lines.append(
                f"| {fmt_md_code(r.get('target'))} | {fmt_md_code(r.get('suite'))} | {escape_md_cell(r.get('metric'))} | "
                f"{escape_md_cell(r.get('baseline'))} | {escape_md_cell(r.get('head'))} | {d_str} | "
                f"{escape_md_cell(r.get('detail') or '')} |"
            )
        lines.append("")

    if external_failures:
        lines.append("## External / Environment Failures (`cargo` also failed)")
        lines.append("")
        lines.append("| Target | Suite | Metric | Baseline | Head | Detail |")
        lines.append("|---|---|---|---|---|---|")
        for r in external_failures:
            lines.append(
                f"| {fmt_md_code(r.get('target'))} | {fmt_md_code(r.get('suite'))} | {escape_md_cell(r.get('metric'))} | "
                f"{escape_md_cell(r.get('baseline'))} | {escape_md_cell(r.get('head'))} | "
                f"{escape_md_cell(r.get('detail') or '')} |"
            )
        lines.append("")

    if noisy_list:
        lines.append("## Noisy / Insignificant Timing Deltas (informational)")
        lines.append("")
        lines.append("| Target | Suite | Metric | Baseline | Head | Delta | Filter reason |")
        lines.append("|---|---|---|---|---|---:|---|")
        for r in noisy_list:
            d_str = f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "-"
            b_val = _fmt_sec(r.get("baseline"), 4) if isinstance(r.get("baseline"), (int, float)) else escape_md_cell(r.get("baseline"))
            h_val = _fmt_sec(r.get("head"), 4) if isinstance(r.get("head"), (int, float)) else escape_md_cell(r.get("head"))
            lines.append(
                f"| {fmt_md_code(r.get('target'))} | {fmt_md_code(r.get('suite'))} | {escape_md_cell(r.get('metric'))} | "
                f"{b_val} | {h_val} | {d_str} | {escape_md_cell(r.get('detail') or '')} |"
            )
        lines.append("")

    target_blocks: dict[str, dict[str, Any]] = {}
    if report.get("targets"):
        target_blocks = report["targets"]
    else:
        tgt = (report.get("host") or {}).get("target", "host")
        target_blocks = {tgt: {"host": report.get("host", {}), "suites": report.get("suites", {})}}

    for tgt, block in target_blocks.items():
        suites = block.get("suites", {})
        if len(target_blocks) > 1:
            lines.append(f"## Target: {fmt_md_code(tgt)}")
            lines.append("")

        # 1. programs
        prog = suites.get("programs")
        if prog:
            lines.append("### Programs (`bench/programs/*.rs`)")
            lines.append("")
            if prog.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(prog.get('reason', 'unavailable'))}_")
                lines.append("")
            elif prog.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(prog.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                prog_rows = prog.get("programs", [])
                cmp_cols = [
                    c for c in ALL_COMPARE_COMPILERS if any(c in r for r in prog_rows)
                ]
                has_cpu = any(
                    (r.get(k) or {}).get("runtime_cpu_median_s") is not None
                    for r in prog_rows
                    for k in ("cargo", "baseline", "head")
                )
                has_ir = any(
                    (r.get(k) or {}).get("cachegrind_ir") is not None
                    for r in prog_rows
                    for k in ("cargo", "baseline", "head")
                )
                cmp_titles = {"cranelift": "Cranelift", "blaze": "Blaze"}
                cmp_short = {"cranelift": "clif", "blaze": "blaze"}
                extra_hdr = ""
                extra_align = ""
                if has_cpu:
                    extra_hdr += f" CPU (`{base_label}` / `{head_label}` / Δ) |"
                    extra_align += "---:|"
                if has_ir:
                    extra_hdr += f" `Ir` (`cargo` / `{base_label}` / `{head_label}` / Δ) |"
                    extra_align += "---:|"
                if not cmp_cols:
                    lines.append(
                        f"| Program | Status | Cargo run | `{base_label}` run | `{head_label}` run | Δ vs `{base_label}` | Compile (`cargo` / `{base_label}` / `{head_label}`) | Size (`cargo` / `{base_label}` / `{head_label}`) |{extra_hdr}"
                    )
                    lines.append(f"|---|---|---:|---:|---:|---:|---:|---:|{extra_align}")
                    for r in prog_rows:
                        c, b, h = r["cargo"], r["baseline"], r["head"]
                        b_ok = bool(b.get("compiled"))
                        h_ok = bool(h.get("compiled"))
                        comp_str = f"{_fmt_sec(c.get('compile_wall_s'))} / {_fmt_sec(b.get('compile_wall_s'))} / {_fmt_sec(h.get('compile_wall_s'))}"
                        size_str = f"{format_bytes(c.get('binary_size_bytes'))} / {format_bytes(b.get('binary_size_bytes'))} / {format_bytes(h.get('binary_size_bytes'))}"
                        rt_ok = b_ok and h_ok and b.get("runtime_error") is None and h.get("runtime_error") is None
                        rt_delta = (
                            _fmt_wall_runtime_delta(
                                b,
                                h,
                                max_reg,
                                abs_noise_floor_s=noise_floor_s,
                            )
                            if rt_ok
                            else "-"
                        )
                        extra_cells = ""
                        if has_cpu:
                            cpu_d = (
                                _fmt_timing_delta(
                                    h.get("runtime_cpu_median_s"),
                                    b.get("runtime_cpu_median_s"),
                                    max_reg,
                                    base_samples=b.get("runtime_cpu_samples_s"),
                                    head_samples=h.get("runtime_cpu_samples_s"),
                                    abs_noise_floor_s=noise_floor_s,
                                )
                                if rt_ok
                                else "-"
                            )
                            extra_cells += f" {_fmt_sec(b.get('runtime_cpu_median_s'), 3)} / {_fmt_sec(h.get('runtime_cpu_median_s'), 3)} / {cpu_d} |"
                        if has_ir:
                            ir_d = (
                                _fmt_delta(h.get("cachegrind_ir"), b.get("cachegrind_ir"), ir_threshold)
                                if (b_ok and h_ok)
                                else "-"
                            )
                            extra_cells += (
                                f" {_fmt_ir_compact(c.get('cachegrind_ir'))} / "
                                f"{_fmt_ir_compact(b.get('cachegrind_ir'))} / "
                                f"{_fmt_ir_compact(h.get('cachegrind_ir'))} / {ir_d} |"
                            )
                        lines.append(
                            f"| {fmt_md_code(r.get('name'))} | {escape_md_cell(r.get('status'))} | {_fmt_sec(c.get('runtime_median_s'), 3)} | "
                            f"{_fmt_sec(b.get('runtime_median_s'), 3)} | {_fmt_sec(h.get('runtime_median_s'), 3)} | "
                            f"{rt_delta} | "
                            f"{comp_str} | {size_str} |{extra_cells}"
                        )
                else:
                    cmp_run_hdr = "".join(f" {cmp_titles[c]} run |" for c in cmp_cols)
                    cmp_align = "".join("---:|" for _ in cmp_cols)
                    short_list = " / ".join(
                        ["`cargo`", *(f"`{cmp_short[c]}`" for c in cmp_cols), f"`{base_label}`", f"`{head_label}`"]
                    )
                    lines.append(
                        f"| Program | Status | Cargo run |{cmp_run_hdr} `{base_label}` run | `{head_label}` run | Δ vs `{base_label}` | Compile ({short_list}) | Size ({short_list}) |{extra_hdr}"
                    )
                    lines.append(f"|---|---|---:|{cmp_align}---:|---:|---:|---:|---:|{extra_align}")
                    for r in prog_rows:
                        c, b, h = r["cargo"], r["baseline"], r["head"]
                        b_ok = bool(b.get("compiled"))
                        h_ok = bool(h.get("compiled"))
                        cmp_run_cells = "".join(
                            f" {_fmt_compare_prog_run(r.get(col))} |" for col in cmp_cols
                        )
                        comp_parts = [
                            _fmt_sec(c.get("compile_wall_s")),
                            *(_fmt_compare_prog_compile(r.get(col)) for col in cmp_cols),
                            _fmt_sec(b.get("compile_wall_s")),
                            _fmt_sec(h.get("compile_wall_s")),
                        ]
                        size_parts = [
                            format_bytes(c.get("binary_size_bytes")),
                            *(format_bytes((r.get(col) or {}).get("binary_size_bytes")) for col in cmp_cols),
                            format_bytes(b.get("binary_size_bytes")),
                            format_bytes(h.get("binary_size_bytes")),
                        ]
                        rt_ok = b_ok and h_ok and b.get("runtime_error") is None and h.get("runtime_error") is None
                        rt_delta = (
                            _fmt_wall_runtime_delta(
                                b,
                                h,
                                max_reg,
                                abs_noise_floor_s=noise_floor_s,
                            )
                            if rt_ok
                            else "-"
                        )
                        extra_cells = ""
                        if has_cpu:
                            cpu_d = (
                                _fmt_timing_delta(
                                    h.get("runtime_cpu_median_s"),
                                    b.get("runtime_cpu_median_s"),
                                    max_reg,
                                    base_samples=b.get("runtime_cpu_samples_s"),
                                    head_samples=h.get("runtime_cpu_samples_s"),
                                    abs_noise_floor_s=noise_floor_s,
                                )
                                if rt_ok
                                else "-"
                            )
                            extra_cells += f" {_fmt_sec(b.get('runtime_cpu_median_s'), 3)} / {_fmt_sec(h.get('runtime_cpu_median_s'), 3)} / {cpu_d} |"
                        if has_ir:
                            ir_d = (
                                _fmt_delta(h.get("cachegrind_ir"), b.get("cachegrind_ir"), ir_threshold)
                                if (b_ok and h_ok)
                                else "-"
                            )
                            extra_cells += (
                                f" {_fmt_ir_compact(c.get('cachegrind_ir'))} / "
                                f"{_fmt_ir_compact(b.get('cachegrind_ir'))} / "
                                f"{_fmt_ir_compact(h.get('cachegrind_ir'))} / {ir_d} |"
                            )
                        lines.append(
                            f"| {fmt_md_code(r.get('name'))} | {escape_md_cell(r.get('status'))} | {_fmt_sec(c.get('runtime_median_s'), 3)} |"
                            f"{cmp_run_cells} {_fmt_sec(b.get('runtime_median_s'), 3)} | {_fmt_sec(h.get('runtime_median_s'), 3)} | "
                            f"{rt_delta} | "
                            f"{' / '.join(comp_parts)} | {' / '.join(size_parts)} |{extra_cells}"
                        )
                lines.append("")

        # 1.5. kernels (20 O3 crypto/hash/SIMD/inflate/auto-vec)
        kernels = suites.get("kernels")
        if kernels:
            lines.append("### Kernels (`bench/kernels`, 20 O3 crypto/hash/SIMD/inflate/auto-vec)")
            lines.append("")
            if kernels.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(kernels.get('reason', 'unavailable'))}_")
                lines.append("")
            elif kernels.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(kernels.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                krows = kernels.get("kernels", [])
                kbuild = kernels.get("build") or {}
                cb = kbuild.get("cargo") or {}
                bb = kbuild.get("baseline") or {}
                hb = kbuild.get("head") or {}
                c_ok = _side_build_ok(cb) if kbuild else True
                b_ok = _side_build_ok(bb) if kbuild else True
                h_ok = _side_build_ok(hb) if kbuild else True
                bh_ok = b_ok and h_ok

                def _fmt_k_ms(val: float | None) -> str:
                    if val is None:
                        return "-"
                    return f"{val * 1000.0:.2f} ms"

                def _fmt_k_ratio(val: float | None) -> str:
                    if val is None:
                        return "-"
                    return f"{val:.4f}x"

                k_count = int(kernels.get("kernel_count") or len(krows))
                ck_ok_cnt = int(
                    kernels.get("checksum_identical_count")
                    if kernels.get("checksum_identical_count") is not None
                    else sum(1 for r in krows if r.get("checksum_identical"))
                )
                geo_hc = kernels.get("geomean_head_over_cargo")
                geo_bc = kernels.get("geomean_baseline_over_cargo")
                geo_hb = kernels.get("geomean_head_over_baseline")
                lt1_h = kernels.get("lt_1x_llvm_head")
                if lt1_h is None:
                    lt1_h = sum(1 for r in krows if r.get("head_over_cargo") is not None and r["head_over_cargo"] < 1.0)
                lt1_b = kernels.get("lt_1x_llvm_baseline")
                if lt1_b is None:
                    lt1_b = sum(
                        1 for r in krows if r.get("baseline_over_cargo") is not None and r["baseline_over_cargo"] < 1.0
                    )
                tc_str = fmt_md_code(kernels.get("toolchain") or "")
                runs_n = kernels.get("runs") or "-"
                ck_summary = f"{ck_ok_cnt}/{k_count} identical" if ck_ok_cnt == k_count and k_count > 0 else f"**{ck_ok_cnt}/{k_count} MISMATCH**"
                fb_b = int(bb.get("fallbacks", 0))
                fb_h = int(hb.get("fallbacks", 0))
                fb_summary = f"`{base_label}`={fb_b}, `{head_label}`={fb_h}" if fb_h == 0 else f"`{base_label}`={fb_b}, `{head_label}`=**{fb_h}**"
                lines.append(
                    f"- **Toolchain:** {tc_str} | **Rounds:** `{runs_n}` | "
                    f"**Geomean vs LLVM:** `{head_label}`={_fmt_k_ratio(geo_hc)}, `{base_label}`={_fmt_k_ratio(geo_bc)} | "
                    f"**Geomean `{head_label}`/`{base_label}`:** {_fmt_k_ratio(geo_hb)} | "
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
                lines.append(
                    f"| Kernel | `cargo` (LLVM) | `forge {base_label}` | `forge {head_label}` | "
                    f"`{head_label}` / LLVM | `{base_label}` / LLVM | Δ `{head_label}` vs `{base_label}` | Checksum |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
                for kr in krows:
                    ck_v = kr.get("cargo") or {}
                    bk_v = kr.get("baseline") or {}
                    hk_v = kr.get("head") or {}
                    rt_ok = bh_ok and bk_v.get("error") is None and hk_v.get("error") is None
                    k_delta = (
                        _fmt_timing_delta(
                            hk_v.get("median_s"),
                            bk_v.get("median_s"),
                            max_reg,
                            base_samples=bk_v.get("samples_s"),
                            head_samples=hk_v.get("samples_s"),
                            abs_noise_floor_s=noise_floor_s,
                        )
                        if rt_ok
                        else "-"
                    )
                    if kr.get("checksum_identical"):
                        ck_cell = f"`{escape_md_cell(kr.get('checksum') or 'ok', max_len=24)}`"
                    elif hk_v.get("error") or ck_v.get("error") or bk_v.get("error"):
                        ck_cell = "**err**"
                    else:
                        ck_cell = "**MISMATCH**"
                    lines.append(
                        f"| {fmt_md_code(kr.get('name'))} | {_fmt_k_ms(ck_v.get('median_s'))} | "
                        f"{_fmt_k_ms(bk_v.get('median_s'))} | {_fmt_k_ms(hk_v.get('median_s'))} | "
                        f"{_fmt_k_ratio(kr.get('head_over_cargo'))} | {_fmt_k_ratio(kr.get('baseline_over_cargo'))} | "
                        f"{k_delta} | {ck_cell} |"
                    )
                geo_hb_pct = f"{(geo_hb - 1.0) * 100.0:+.2f}%" if geo_hb is not None else "-"
                lines.append(
                    f"| **Geomean** (`< 1.000x` LLVM: {lt1_h}/{k_count} vs {lt1_b}/{k_count}) | - | - | - | "
                    f"**{_fmt_k_ratio(geo_hc)}** | **{_fmt_k_ratio(geo_bc)}** | **{geo_hb_pct}** | {ck_summary} |"
                )
                lines.append("")
                if kbuild and not (c_ok and b_ok and h_ok):
                    for s_label, s_obj, s_ok in (
                        ("`cargo`", cb, c_ok),
                        (f"`forge {base_label}`", bb, b_ok),
                        (f"`forge {head_label}`", hb, h_ok),
                    ):
                        if not s_ok and s_obj.get("error"):
                            lines.append(f"- **{s_label} build failed:** {escape_md_cell(s_obj.get('error'))}")
                    lines.append("")

        # 2. Cargo projects
        for pname in CARGO_PROJECT_SUITES:
            sd = suites.get(pname)
            if not sd:
                continue
            lines.append(f"### `{pname}` ({fmt_md_code(sd.get('toolchain', ''))})")
            lines.append("")
            if sd.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(sd.get('reason', 'unavailable'))}_")
                lines.append("")
                continue
            if sd.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(sd.get('error', 'unexpected error'))}_")
                lines.append("")
                continue
            c, b, h = sd["cargo"], sd["baseline"], sd["head"]
            c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
            ch_ok = c_ok and h_ok
            bh_ok = b_ok and h_ok
            cmp_cols = [col for col in ALL_COMPARE_COMPILERS if col in sd]
            cmp_titles = {"cranelift": "Cranelift", "blaze": "Blaze"}
            cmp_objs = [(col, cmp_titles[col], sd[col], _side_build_ok(sd[col])) for col in cmp_cols]
            all_objs = [c, *(obj for _, _, obj, _ in cmp_objs), b, h]
            all_ok = c_ok and b_ok and h_ok and all(ok for _, _, _, ok in cmp_objs)

            cmp_hdr = "".join(f" {title} |" for _, title, _, _ in cmp_objs)
            cmp_sep = "".join("---:|" for _ in cmp_objs)
            lines.append(
                f"| Metric | `cargo` (LLVM) |{cmp_hdr} `forge {base_label}` | `forge {head_label}` | Head vs Cargo | Δ Head vs `{base_label}` |"
            )
            lines.append(f"|---|---:|{cmp_sep}---:|---:|---:|---:|")
            if not all_ok:
                cmp_st = "".join(f" {_fmt_md_status(obj)} |" for _, _, obj, _ in cmp_objs)
                lines.append(
                    f"| Status | {_fmt_md_status(c)} |{cmp_st} {_fmt_md_status(b)} | {_fmt_md_status(h)} | - | - |"
                )
            cmp_cold = "".join(f" {_fmt_build_wall(obj, ok)} |" for _, _, obj, ok in cmp_objs)
            lines.append(
                f"| Cold build (wall) | {_fmt_build_wall(c, c_ok)} |{cmp_cold} {_fmt_build_wall(b, b_ok)} | "
                f"{_fmt_build_wall(h, h_ok)} | {_fmt_speedup(c.get('cold_wall_s'), h.get('cold_wall_s')) if ch_ok else '-'} | "
                f"{_fmt_timing_delta(h.get('cold_wall_s'), b.get('cold_wall_s'), max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else '-'} |"
            )
            cmp_warm = "".join(f" {_fmt_sec(obj.get('warm_wall_s'))} |" for _, _, obj, _ in cmp_objs)
            lines.append(
                f"| Warm rebuild (wall) | {_fmt_sec(c.get('warm_wall_s'))} |{cmp_warm} {_fmt_sec(b.get('warm_wall_s'))} | "
                f"{_fmt_sec(h.get('warm_wall_s'))} | {_fmt_speedup(c.get('warm_wall_s'), h.get('warm_wall_s')) if ch_ok else '-'} | "
                f"{_fmt_timing_delta(h.get('warm_wall_s'), b.get('warm_wall_s'), max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else '-'} |"
            )
            cmp_noop = "".join(f" {_fmt_sec(obj.get('noop_wall_s'))} |" for _, _, obj, _ in cmp_objs)
            lines.append(
                f"| No-op rebuild (wall) | {_fmt_sec(c.get('noop_wall_s'))} |{cmp_noop} {_fmt_sec(b.get('noop_wall_s'))} | "
                f"{_fmt_sec(h.get('noop_wall_s'))} | {_fmt_speedup(c.get('noop_wall_s'), h.get('noop_wall_s')) if ch_ok else '-'} | "
                f"{_fmt_timing_delta(h.get('noop_wall_s'), b.get('noop_wall_s'), max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else '-'} |"
            )
            cmp_size = "".join(f" {format_bytes(obj.get('binary_size_bytes'))} |" for _, _, obj, _ in cmp_objs)
            lines.append(
                f"| Binary size | {format_bytes(c.get('binary_size_bytes'))} |{cmp_size} {format_bytes(b.get('binary_size_bytes'))} | "
                f"{format_bytes(h.get('binary_size_bytes'))} | {_fmt_delta(h.get('binary_size_bytes'), c.get('binary_size_bytes'), 9999) if ch_ok else '-'} | "
                f"{_fmt_delta(h.get('binary_size_bytes'), b.get('binary_size_bytes'), max_reg) if bh_ok else '-'} |"
            )
            if any(x.get("stripped_size_bytes") is not None for x in all_objs):
                cmp_strip = "".join(f" {format_bytes(obj.get('stripped_size_bytes'))} |" for _, _, obj, _ in cmp_objs)
                lines.append(
                    f"| Stripped size | {format_bytes(c.get('stripped_size_bytes'))} |{cmp_strip} {format_bytes(b.get('stripped_size_bytes'))} | "
                    f"{format_bytes(h.get('stripped_size_bytes'))} | {_fmt_delta(h.get('stripped_size_bytes'), c.get('stripped_size_bytes'), 9999) if ch_ok else '-'} | "
                    f"{_fmt_delta(h.get('stripped_size_bytes'), b.get('stripped_size_bytes'), max_reg) if bh_ok else '-'} |"
                )
            if any(x.get("runtime_median_s") is not None for x in all_objs):
                cmp_rt = "".join(
                    f" {'err' if obj.get('runtime_error') else _fmt_sec(obj.get('runtime_median_s'), 3)} |"
                    for _, _, obj, _ in cmp_objs
                )
                lines.append(
                    f"| Runtime (median) | {_fmt_sec(c.get('runtime_median_s'), 3)} |{cmp_rt} {_fmt_sec(b.get('runtime_median_s'), 3)} | "
                    f"{_fmt_sec(h.get('runtime_median_s'), 3)} | {_fmt_speedup(c.get('runtime_median_s'), h.get('runtime_median_s')) if ch_ok else '-'} | "
                    f"{_fmt_wall_runtime_delta(b, h, max_reg, abs_noise_floor_s=noise_floor_s) if bh_ok else '-'} |"
                )
            if any(x.get("runtime_cpu_median_s") is not None for x in all_objs):
                cmp_cpu = "".join(
                    f" {'err' if obj.get('runtime_error') else _fmt_sec(obj.get('runtime_cpu_median_s'), 3)} |"
                    for _, _, obj, _ in cmp_objs
                )
                lines.append(
                    f"| Runtime CPU (median) | {_fmt_sec(c.get('runtime_cpu_median_s'), 3)} |{cmp_cpu} {_fmt_sec(b.get('runtime_cpu_median_s'), 3)} | "
                    f"{_fmt_sec(h.get('runtime_cpu_median_s'), 3)} | {_fmt_speedup(c.get('runtime_cpu_median_s'), h.get('runtime_cpu_median_s')) if ch_ok else '-'} | "
                    f"{_fmt_timing_delta(h.get('runtime_cpu_median_s'), b.get('runtime_cpu_median_s'), max_reg, base_samples=b.get('runtime_cpu_samples_s'), head_samples=h.get('runtime_cpu_samples_s'), abs_noise_floor_s=noise_floor_s) if bh_ok else '-'} |"
                )
            if any(x.get("cachegrind_ir") is not None for x in (c, b, h)):
                cmp_ir = "".join(" - |" for _ in cmp_objs)
                c_ir_str = f"{c['cachegrind_ir']:,}" if c.get("cachegrind_ir") is not None else "-"
                b_ir_str = f"{b['cachegrind_ir']:,}" if b.get("cachegrind_ir") is not None else "-"
                h_ir_str = f"{h['cachegrind_ir']:,}" if h.get("cachegrind_ir") is not None else "-"
                lines.append(
                    f"| Instructions (`Ir`) | {c_ir_str} |{cmp_ir} {b_ir_str} | {h_ir_str} | "
                    f"{_fmt_delta(h.get('cachegrind_ir'), c.get('cachegrind_ir'), 9999) if ch_ok else '-'} | "
                    f"{_fmt_delta(h.get('cachegrind_ir'), b.get('cachegrind_ir'), ir_threshold) if bh_ok else '-'} |"
                )
            fb_delta = f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"
            cmp_fb = "".join(" - |" for _ in cmp_objs)
            lines.append(
                f"| LLVM fallbacks | 0 |{cmp_fb} {b.get('fallbacks', 0)} | {h.get('fallbacks', 0)} | - | {fb_delta} |"
            )
            http = sd.get("http")
            if http and http["status"] == "ok":
                lines.append("| Identical JSON | - | yes | yes | - | - |")
                for profile in http["profiles"]:
                    n = len(profile["cpus"])
                    medians = profile["medians"]
                    for key, title in (("req_s", "req/s"), ("p50_us", "p50 us"), ("p95_us", "p95 us"),
                                       ("p99_us", "p99 us"), ("peak_rss_bytes", "peak RSS bytes"),
                                       ("l1i_misses_per_request", "L1i misses/req")):
                        if all(key in medians[k] for k in ("cargo", "baseline", "head")):
                            cv, bv, hv = (medians[k][key] for k in ("cargo", "baseline", "head"))
                            lines.append(f"| {n} CPU {title} | {cv:,.2f} | {bv:,.2f} | {hv:,.2f} | "
                                         f"{_fmt_delta(hv, cv, 9999)} | {_fmt_delta(hv, bv, 9999)} |")
            elif http:
                lines.extend(["", f"HTTP {http['status']}: {escape_md_cell(http['reason'])}"])
            if sd.get("identical_stdout") is not None:
                def _fmt_cmp_stdout(obj: dict[str, Any], ok: bool) -> str:
                    if not ok:
                        return "-"
                    if obj.get("runtime_error"):
                        return "err"
                    om = obj.get("output_matches_cargo")
                    if om is True:
                        return "yes"
                    if om is False:
                        return "**NO**"
                    return "-"
                cmp_out = "".join(f" {_fmt_cmp_stdout(obj, ok)} |" for _, _, obj, ok in cmp_objs)
                lines.append(
                    f"| Identical stdout | - |{cmp_out} - | {'yes' if sd['identical_stdout'] else '**NO**'} | - | - |"
                )
            lines.append("")
            if not all_ok or any(obj.get("runtime_error") for _, _, obj, _ in cmp_objs):
                notes: list[str] = []
                for s_label, s_obj, s_ok in (
                    ("`cargo`", c, c_ok),
                    (f"`forge {base_label}`", b, b_ok),
                    (f"`forge {head_label}`", h, h_ok),
                ):
                    if not s_ok and s_obj.get("error"):
                        notes.append(f"- **{s_label} failed:** {escape_md_cell(s_obj.get('error'))}")
                for _, title, obj, ok in cmp_objs:
                    if not ok and obj.get("error"):
                        verb = "skipped" if obj.get("status") == "skipped" else "failed"
                        notes.append(f"- **{title} (informational) {verb}:** {escape_md_cell(obj.get('error'))}")
                    elif ok and obj.get("runtime_error"):
                        notes.append(f"- **{title} (informational) runtime error:** {escape_md_cell(obj.get('runtime_error'))}")
                if notes:
                    lines.extend(notes)
                    lines.append("")

        # 2.5. shopify (wasm32-wasip1)
        shopify = suites.get("shopify")
        if shopify:
            lines.append("### Shopify Function (wasm32-wasip1)")
            lines.append("")
            if shopify.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(shopify.get('reason', 'unavailable'))}_")
                lines.append("")
            elif shopify.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(shopify.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                size_lim = SHOPIFY_SIZE_LIMIT
                instr_lim = SHOPIFY_INSTR_LIMIT
                runner_name = escape_md_cell(shopify.get("runner") or "unknown", max_len=64)
                tc_name = fmt_md_code(shopify.get("toolchain") or "")
                lines.append(
                    f"- **Toolchain:** {tc_name} | **Runner:** `{runner_name}` | "
                    f"**Limits:** {size_lim // 1024} KB `.wasm`, {instr_lim:,} executed instructions (`(!)` = over, hard-fail) | "
                    f"**Deterministic gate:** `{ir_threshold:.1f}%`"
                )
                lines.append("")
                lines.append(
                    f"| Profile | Variant | Size (% of {size_lim // 1024} KB) | gzip -9 | Code / Static Instrs / Locals | "
                    f"Exec 3L / 50L / 200L | Clean / Incr | JSON | Fallbacks | "
                    f"Δ `{head_label}` vs `{base_label}` (Size / Static / Exec 3L / 50L / 200L / Clean / Incr) |"
                )
                lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")

                def _fmt_kb(val: int | None) -> str:
                    if val is None:
                        return "-"
                    return f"{val / 1024:.1f} KB"

                def _fmt_exec(val: int | None) -> str:
                    if val is None:
                        return "-"
                    mark = " (!)" if val > instr_lim else ""
                    return f"{val:,}{mark}"

                shopify_notes: list[str] = []
                for prow in shopify.get("profiles", []):
                    prof_name = prow.get("profile", "")
                    c = prow.get("cargo") or {}
                    b = prow.get("baseline") or {}
                    h = prow.get("head") or {}
                    c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
                    bh_ok = b_ok and h_ok

                    for v_key, v_label, v_obj, v_ok in (
                        ("cargo", "`cargo` (LLVM)", c, c_ok),
                        ("baseline", f"`forge {base_label}`", b, b_ok),
                        ("head", f"`forge {head_label}`", h, h_ok),
                    ):
                        sz = v_obj.get("wasm_size_bytes")
                        if sz is not None:
                            pct = (100.0 * sz / size_lim) if size_lim > 0 else 0.0
                            over = " (!)" if sz > size_lim else ""
                            size_cell = f"{_fmt_kb(sz)} ({pct:.0f}%){over}"
                        else:
                            size_cell = "-"

                        gz_val = (
                            v_obj.get("gzip_size_bytes")
                            if v_obj.get("gzip_size_bytes") is not None
                            else v_obj.get("gzip_bytes")
                        )
                        gz_cell = _fmt_kb(gz_val)

                        cb = v_obj.get("code_bytes")
                        si = v_obj.get("static_instrs")
                        loc = v_obj.get("locals")
                        if cb is not None or si is not None or loc is not None:
                            code_cell = (
                                f"{_fmt_kb(cb)} / "
                                f"{f'{si:,}' if si is not None else '-'} / "
                                f"{f'{loc:,}' if loc is not None else '-'}"
                            )
                        else:
                            code_cell = "-"

                        e3, e50, e200 = v_obj.get("exec_3"), v_obj.get("exec_50"), v_obj.get("exec_200")
                        if e3 is not None or e50 is not None or e200 is not None:
                            exec_cell = f"{_fmt_exec(e3)} / {_fmt_exec(e50)} / {_fmt_exec(e200)}"
                        else:
                            exec_cell = "-"

                        if v_ok:
                            build_cell = f"{_fmt_sec(v_obj.get('clean_wall_s'))} / {_fmt_sec(v_obj.get('incr_wall_s'))}"
                        else:
                            cw = v_obj.get("clean_wall_s")
                            build_cell = f"failed ({_fmt_sec(cw)})" if cw is not None else "failed"

                        if not v_ok:
                            json_cell = _fmt_md_status(v_obj)
                        elif v_key == "cargo":
                            json_cell = "yes"
                        elif v_obj.get("output_matches_cargo") is True:
                            json_cell = "yes"
                        elif v_obj.get("output_matches_cargo") is False:
                            json_cell = "**NO**"
                        else:
                            json_cell = "-"

                        fb_cell = "0" if v_key == "cargo" else str(v_obj.get("fallbacks", 0))

                        if v_key == "head" and bh_ok:
                            delta_cell = (
                                f"{_fmt_delta(h.get('wasm_size_bytes'), b.get('wasm_size_bytes'), ir_threshold)} / "
                                f"{_fmt_delta(h.get('static_instrs'), b.get('static_instrs'), ir_threshold)} / "
                                f"{_fmt_delta(h.get('exec_3'), b.get('exec_3'), ir_threshold)} / "
                                f"{_fmt_delta(h.get('exec_50'), b.get('exec_50'), ir_threshold)} / "
                                f"{_fmt_delta(h.get('exec_200'), b.get('exec_200'), ir_threshold)} / "
                                f"{_fmt_delta(h.get('clean_wall_s'), b.get('clean_wall_s'), max_reg)} / "
                                f"{_fmt_delta(h.get('incr_wall_s'), b.get('incr_wall_s'), max_reg)}"
                            )
                        else:
                            delta_cell = "-"

                        lines.append(
                            f"| {fmt_md_code(prof_name)} | {v_label} | {size_cell} | {gz_cell} | {code_cell} | "
                            f"{exec_cell} | {build_cell} | {json_cell} | {fb_cell} | {delta_cell} |"
                        )

                        if not v_ok and v_obj.get("error"):
                            shopify_notes.append(
                                f"- **{fmt_md_code(prof_name)} / {v_label} failed:** {escape_md_cell(v_obj.get('error'))}"
                            )

                    for mm in prow.get("json_mismatches", []):
                        if isinstance(mm, dict):
                            shopify_notes.append(
                                f"- **{fmt_md_code(prof_name)} JSON mismatch ({escape_md_cell(mm.get('variant'))}, "
                                f"{escape_md_cell(mm.get('cart_lines'))}L):** {escape_md_cell(mm.get('detail') or '')}"
                            )

                lines.append("")
                if shopify_notes:
                    lines.extend(shopify_notes)
                    lines.append("")

        # 3.5. poquelin (real-world multi-crate workflow suite)
        poq = suites.get("poquelin")
        if poq:
            poq_tc = fmt_md_code(poq.get("toolchain") or "")
            poq_ref_short = fmt_md_code(str(poq.get("ref") or "")[:10])
            lines.append(f"### `poquelin` ({poq_tc}, {poq_ref_short})")
            lines.append("")
            if poq.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(poq.get('reason', 'unavailable'))}_")
                lines.append("")
            elif poq.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(poq.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                c, b, h = poq["cargo"], poq["baseline"], poq["head"]
                c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
                bh_ok = b_ok and h_ok
                lines.append(
                    f"| Scenario / Metric | `cargo` (LLVM) (wall / CPU) | `forge {base_label}` (wall / CPU) | "
                    f"`forge {head_label}` (wall / CPU) | Head vs Cargo | Δ Head vs `{base_label}` |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|")
                if not (c_ok and b_ok and h_ok):
                    lines.append(
                        f"| Status | {_fmt_md_status(c)} | {_fmt_md_status(b)} | {_fmt_md_status(h)} | - | - |"
                    )

                def _fmt_poq_sc_cell(sc: dict[str, Any] | None) -> str:
                    if not sc:
                        return "-"
                    st = sc.get("status")
                    if st == "skipped":
                        return "skipped"
                    if not _side_build_ok(sc):
                        if sc.get("whole_build_fallback"):
                            return "**failed** (whole-build fallback)"
                        ok_n = int(sc.get("runs_ok") or 0)
                        tot_n = int(sc.get("runs_total") or 0)
                        if tot_n > 1:
                            return f"**failed** ({ok_n}/{tot_n} ok)"
                        return "**failed**"
                    w_str = _fmt_sec(sc.get("wall_median_s"))
                    cpu_str = _fmt_sec(sc.get("cpu_median_s"))
                    return f"{w_str} / {cpu_str}"

                def _fmt_store_stats_cell(st: dict[str, Any] | None) -> str:
                    if not isinstance(st, dict) or st.get("source") == "none":
                        return "-"
                    hits = int(st.get("hits") or 0)
                    misses = int(st.get("misses") or 0)
                    tot = hits + misses
                    if tot == 0:
                        return "-"
                    rate = st.get("hit_rate_pct")
                    rate_s = f"{float(rate):.0f}%" if rate is not None else "-"
                    cl = int(st.get("hits_clone") or 0)
                    hl = int(st.get("hits_hardlink") or 0)
                    cp = int(st.get("hits_copy") or 0)
                    hb = int(st.get("hit_bytes_total") or 0)
                    return f"{hits}/{tot} ({rate_s}) [{cl} clone, {hl} link, {cp} copy; {format_bytes(hb)}]"

                c_scs = c.get("scenarios") or {}
                b_scs = b.get("scenarios") or {}
                h_scs = h.get("scenarios") or {}
                for sc_name in POQUELIN_SCENARIOS:
                    c_sc = c_scs.get(sc_name) or {}
                    b_sc = b_scs.get(sc_name) or {}
                    h_sc = h_scs.get(sc_name) or {}
                    if not c_sc and not b_sc and not h_sc:
                        continue
                    c_sc_ok = _side_build_ok(c_sc)
                    b_sc_ok = _side_build_ok(b_sc)
                    h_sc_ok = _side_build_ok(h_sc)
                    runs_n = max(
                        int(c_sc.get("runs_total") or 0),
                        int(b_sc.get("runs_total") or 0),
                        int(h_sc.get("runs_total") or 0),
                    )
                    row_label = f"`{sc_name}` ({runs_n}x med)" if runs_n > 1 else f"`{sc_name}`"
                    vs_cargo = (
                        _fmt_speedup(c_sc.get("wall_median_s"), h_sc.get("wall_median_s"))
                        if (c_sc_ok and h_sc_ok)
                        else "-"
                    )
                    vs_base = (
                        _fmt_timing_delta(
                            h_sc.get("wall_median_s"),
                            b_sc.get("wall_median_s"),
                            max_reg,
                            base_samples=b_sc.get("wall_samples_s"),
                            head_samples=h_sc.get("wall_samples_s"),
                            abs_noise_floor_s=noise_floor_s,
                        )
                        if (b_sc_ok and h_sc_ok)
                        else "-"
                    )
                    lines.append(
                        f"| {row_label} | {_fmt_poq_sc_cell(c_sc)} | {_fmt_poq_sc_cell(b_sc)} | "
                        f"{_fmt_poq_sc_cell(h_sc)} | {vs_cargo} | {vs_base} |"
                    )

                if any(x.get("first_vs_second_edit_ratio") is not None for x in (c, b, h)):
                    def _fmt_ratio(v: Any) -> str:
                        return f"{float(v):.2f}x" if v is not None else "-"
                    lines.append(
                        f"| 1st / 2nd edit ratio (after worktree) | {_fmt_ratio(c.get('first_vs_second_edit_ratio'))} | "
                        f"{_fmt_ratio(b.get('first_vs_second_edit_ratio'))} | {_fmt_ratio(h.get('first_vs_second_edit_ratio'))} | - | - |"
                    )

                def _fmt_poq_bin_cell(side: dict[str, Any], bin_name: str) -> str:
                    info = (side.get("release_binaries") or {}).get(bin_name) or {}
                    raw_b = info.get("binary_size_bytes")
                    strip_b = info.get("stripped_size_bytes")
                    if raw_b is None and strip_b is None:
                        return "-"
                    return f"{format_bytes(raw_b)} / {format_bytes(strip_b)}"

                for bin_name in POQUELIN_RELEASE_BINARIES:
                    c_sz = ((c.get("release_binaries") or {}).get(bin_name) or {}).get("binary_size_bytes")
                    b_sz = ((b.get("release_binaries") or {}).get(bin_name) or {}).get("binary_size_bytes")
                    h_sz = ((h.get("release_binaries") or {}).get(bin_name) or {}).get("binary_size_bytes")
                    c_rel_ok = _side_build_ok(c_scs.get("release"))
                    b_rel_ok = _side_build_ok(b_scs.get("release"))
                    h_rel_ok = _side_build_ok(h_scs.get("release"))
                    lines.append(
                        f"| `{bin_name}` size (raw / stripped) | {_fmt_poq_bin_cell(c, bin_name)} | "
                        f"{_fmt_poq_bin_cell(b, bin_name)} | {_fmt_poq_bin_cell(h, bin_name)} | "
                        f"{_fmt_delta(h_sz, c_sz, 9999) if (c_rel_ok and h_rel_ok) else '-'} | "
                        f"{_fmt_delta(h_sz, b_sz, max_reg) if (b_rel_ok and h_rel_ok) else '-'} |"
                    )

                def _fmt_poq_disk_cell(sc: dict[str, Any] | None, key: str) -> str:
                    d = ((sc or {}).get("disk") or {}).get(key)
                    if not isinstance(d, dict):
                        return "-"
                    return f"{format_bytes(d.get('allocated_bytes'))} / {format_bytes(d.get('apparent_bytes'))}"

                c_sc2, b_sc2, h_sc2 = c_scs.get("second-checkout"), b_scs.get("second-checkout"), h_scs.get("second-checkout")
                if any((x or {}).get("disk") for x in (c_sc2, b_sc2, h_sc2)):
                    c_c2_alloc = (((c_sc2 or {}).get("disk") or {}).get("checkout2_target") or {}).get("allocated_bytes")
                    b_c2_alloc = (((b_sc2 or {}).get("disk") or {}).get("checkout2_target") or {}).get("allocated_bytes")
                    h_c2_alloc = (((h_sc2 or {}).get("disk") or {}).get("checkout2_target") or {}).get("allocated_bytes")
                    lines.append(
                        f"| 2nd checkout disk (alloc / apparent) | {_fmt_poq_disk_cell(c_sc2, 'checkout2_target')} | "
                        f"{_fmt_poq_disk_cell(b_sc2, 'checkout2_target')} | {_fmt_poq_disk_cell(h_sc2, 'checkout2_target')} | "
                        f"{_fmt_delta(h_c2_alloc, c_c2_alloc, 9999)} | {_fmt_delta(h_c2_alloc, b_c2_alloc, 9999)} |"
                    )
                    c_comb_alloc = (((c_sc2 or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                    b_comb_alloc = (((b_sc2 or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                    h_comb_alloc = (((h_sc2 or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                    lines.append(
                        f"| Combined disk c1+c2+store (alloc / app) | {_fmt_poq_disk_cell(c_sc2, 'combined')} | "
                        f"{_fmt_poq_disk_cell(b_sc2, 'combined')} | {_fmt_poq_disk_cell(h_sc2, 'combined')} | "
                        f"{_fmt_delta(h_comb_alloc, c_comb_alloc, 9999)} | {_fmt_delta(h_comb_alloc, b_comb_alloc, 9999)} |"
                    )

                if any((x or {}).get("store_stats") for x in (b_sc2, h_sc2)):
                    lines.append(
                        f"| 2nd checkout store (hits, clone/link/copy) | - | "
                        f"{_fmt_store_stats_cell((b_sc2 or {}).get('store_stats'))} | "
                        f"{_fmt_store_stats_cell((h_sc2 or {}).get('store_stats'))} | - | - |"
                    )

                poq_fb_delta = f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"
                lines.append(
                    f"| LLVM fallbacks (all scenarios) | 0 | {b.get('fallbacks', 0)} | {h.get('fallbacks', 0)} | - | {poq_fb_delta} |"
                )
                lines.append("")
                lines.append(
                    "_Disk `alloc` uses `st_blocks * 512` (hardlinks deduplicated; copy-on-write reflinks are counted once per file)._"
                )
                lines.append("")

                poq_notes: list[str] = []
                for s_label, s_obj, s_ok in (
                    ("`cargo`", c, c_ok),
                    (f"`forge {base_label}`", b, b_ok),
                    (f"`forge {head_label}`", h, h_ok),
                ):
                    if not s_ok and s_obj.get("error"):
                        poq_notes.append(f"- **{s_label} failed:** {escape_md_cell(s_obj.get('error'))}")
                    fb_warn = s_obj.get("forge_fallback_warnings") or {}
                    by_sc = fb_warn.get("by_scenario") or {}
                    if by_sc:
                        sc_list = ", ".join(
                            f"{fmt_md_code(k)} ({v.get('count', 0)})" for k, v in by_sc.items()
                        )
                        poq_notes.append(f"- **{s_label} LLVM fallback warnings:** {sc_list}")
                if poq_notes:
                    lines.extend(poq_notes)
                    lines.append("")

        # 3.6. worktree-stress (multi-worktree parallel & first-edit suite)
        wts = suites.get("worktree-stress")
        if wts:
            wts_tc = fmt_md_code(wts.get("toolchain") or "")
            wts_fix = fmt_md_code(wts.get("fixture") or "builtin-3crate")
            wts_n = int((wts.get("config") or {}).get("worktree_count") or DEFAULT_WORKTREE_STRESS_COUNT)
            lines.append(f"### `worktree-stress` ({wts_tc}, {wts_fix}, {wts_n} worktrees)")
            lines.append("")
            if wts.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(wts.get('reason', 'unavailable'))}_")
                lines.append("")
            elif wts.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(wts.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                c, b, h = wts["cargo"], wts["baseline"], wts["head"]
                c_ok, b_ok, h_ok = _side_build_ok(c), _side_build_ok(b), _side_build_ok(h)
                bh_ok = b_ok and h_ok
                lines.append(
                    f"| Scenario / Metric | `cargo` (wall / RSS / rustc) | `forge {base_label}` (wall / RSS / rustc) | "
                    f"`forge {head_label}` (wall / RSS / rustc) | Head vs Cargo | Δ Head vs `{base_label}` |"
                )
                lines.append("|---|---:|---:|---:|---:|---:|")
                if not (c_ok and b_ok and h_ok):
                    lines.append(
                        f"| Status | {_fmt_md_status(c)} | {_fmt_md_status(b)} | {_fmt_md_status(h)} | - | - |"
                    )

                def _fmt_wts_sc_cell(sc: dict[str, Any] | None) -> str:
                    if not sc:
                        return "-"
                    if sc.get("status") == "skipped":
                        return "skipped"
                    if not _side_build_ok(sc):
                        if sc.get("whole_build_fallback"):
                            return "**failed** (whole-build fallback)"
                        ok_n = int(sc.get("runs_ok") or 0)
                        tot_n = int(sc.get("runs_total") or 0)
                        if tot_n > 1:
                            return f"**failed** ({ok_n}/{tot_n} ok)"
                        return "**failed**"
                    w_val = sc.get("wall_s") if sc.get("wall_s") is not None else sc.get("wall_median_s")
                    w_str = _fmt_sec(w_val)
                    rss_str = format_bytes(sc.get("peak_rss_bytes"))
                    rustc_str = str(int(sc.get("peak_concurrent_rustc") or 0))
                    return f"{w_str} / {rss_str} / {rustc_str}"

                def _fmt_wts_store_cell(st: dict[str, Any] | None) -> str:
                    if not isinstance(st, dict) or st.get("source") == "none":
                        return "-"
                    hits = int(st.get("hits") or 0)
                    misses = int(st.get("misses") or 0)
                    tot = hits + misses
                    if tot == 0:
                        return "-"
                    rate = st.get("hit_rate_pct")
                    rate_s = f"{float(rate):.0f}%" if rate is not None else "-"
                    cl = int(st.get("hits_clone") or 0)
                    hl = int(st.get("hits_hardlink") or 0)
                    cp = int(st.get("hits_copy") or 0)
                    hb = int(st.get("hit_bytes_total") or 0)
                    return f"{hits}/{tot} ({rate_s}) [{cl} clone, {hl} link, {cp} copy; {format_bytes(hb)}]"

                def _fmt_wts_disk_cell(sc: dict[str, Any] | None, key: str = "combined") -> str:
                    d = ((sc or {}).get("disk") or {}).get(key)
                    if not isinstance(d, dict):
                        return "-"
                    return f"{format_bytes(d.get('allocated_bytes'))} / {format_bytes(d.get('apparent_bytes'))}"

                c_scs = c.get("scenarios") or {}
                b_scs = b.get("scenarios") or {}
                h_scs = h.get("scenarios") or {}
                for sc_name in WORKTREE_STRESS_SCENARIOS:
                    c_sc = c_scs.get(sc_name) or {}
                    b_sc = b_scs.get(sc_name) or {}
                    h_sc = h_scs.get(sc_name) or {}
                    if not c_sc and not b_sc and not h_sc:
                        continue
                    c_sc_ok = _side_build_ok(c_sc)
                    b_sc_ok = _side_build_ok(b_sc)
                    h_sc_ok = _side_build_ok(h_sc)
                    c_w = c_sc.get("wall_s") if c_sc.get("wall_s") is not None else c_sc.get("wall_median_s")
                    b_w = b_sc.get("wall_s") if b_sc.get("wall_s") is not None else b_sc.get("wall_median_s")
                    h_w = h_sc.get("wall_s") if h_sc.get("wall_s") is not None else h_sc.get("wall_median_s")
                    row_label = (
                        f"`{sc_name}` (run 1)"
                        if sc_name == "edit-first-after-worktree"
                        else (f"`{sc_name}` (run 2)" if sc_name == "edit-second-after-worktree" else f"`{sc_name}`")
                    )
                    vs_cargo = _fmt_speedup(c_w, h_w) if (c_sc_ok and h_sc_ok) else "-"
                    vs_base = (
                        _fmt_timing_delta(h_w, b_w, max_reg, abs_noise_floor_s=noise_floor_s)
                        if (b_sc_ok and h_sc_ok)
                        else "-"
                    )
                    lines.append(
                        f"| {row_label} | {_fmt_wts_sc_cell(c_sc)} | {_fmt_wts_sc_cell(b_sc)} | "
                        f"{_fmt_wts_sc_cell(h_sc)} | {vs_cargo} | {vs_base} |"
                    )

                if any(x.get("first_vs_second_edit_ratio") is not None for x in (c, b, h)):
                    def _fmt_wts_ratio(v: Any) -> str:
                        return f"{float(v):.2f}x" if v is not None else "-"
                    lines.append(
                        f"| 1st / 2nd edit ratio (after worktree) | {_fmt_wts_ratio(c.get('first_vs_second_edit_ratio'))} | "
                        f"{_fmt_wts_ratio(b.get('first_vs_second_edit_ratio'))} | {_fmt_wts_ratio(h.get('first_vs_second_edit_ratio'))} | - | - |"
                    )

                for disk_sc, disk_label in (
                    ("parallel-4wt-cold", f"{wts_n}-wt cold combined disk (alloc / app)"),
                    ("parallel-4wt-divergent-edits", f"{wts_n}-wt divergent combined disk (alloc / app)"),
                    ("second-checkout", "Fresh worktree+store disk (alloc / app)"),
                ):
                    c_ds, b_ds, h_ds = c_scs.get(disk_sc), b_scs.get(disk_sc), h_scs.get(disk_sc)
                    if any((x or {}).get("disk") for x in (c_ds, b_ds, h_ds)):
                        c_alloc = (((c_ds or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                        b_alloc = (((b_ds or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                        h_alloc = (((h_ds or {}).get("disk") or {}).get("combined") or {}).get("allocated_bytes")
                        lines.append(
                            f"| {disk_label} | {_fmt_wts_disk_cell(c_ds)} | {_fmt_wts_disk_cell(b_ds)} | "
                            f"{_fmt_wts_disk_cell(h_ds)} | {_fmt_delta(h_alloc, c_alloc, 9999)} | {_fmt_delta(h_alloc, b_alloc, 9999)} |"
                        )

                wts_fb_delta = f"{int(h.get('fallbacks', 0)) - int(b.get('fallbacks', 0)):+d}" if bh_ok else "-"
                lines.append(
                    f"| LLVM fallbacks (all scenarios) | 0 | {b.get('fallbacks', 0)} | {h.get('fallbacks', 0)} | - | {wts_fb_delta} |"
                )
                lines.append("")

                store_rows: list[str] = []
                for sc_name in WORKTREE_STRESS_SCENARIOS:
                    b_st = (b_scs.get(sc_name) or {}).get("store_stats")
                    h_st = (h_scs.get(sc_name) or {}).get("store_stats")
                    if _fmt_wts_store_cell(b_st) != "-" or _fmt_wts_store_cell(h_st) != "-":
                        store_rows.append(
                            f"| `{sc_name}` | {_fmt_wts_store_cell(b_st)} | {_fmt_wts_store_cell(h_st)} |"
                        )
                if store_rows:
                    lines.append("#### Store Restore Breakdown (`FORGE_VERBOSE=1`)")
                    lines.append("")
                    lines.append(
                        f"| Scenario | `forge {base_label}` (hits/total, clone/link/copy) | "
                        f"`forge {head_label}` (hits/total, clone/link/copy) |"
                    )
                    lines.append("|---|---|---|")
                    lines.extend(store_rows)
                    lines.append("")

                lines.append(
                    "_Peak RSS & concurrent `rustc` sampled across all worker process trees; "
                    "disk `alloc` uses `st_blocks * 512` (hardlinks deduplicated by `(st_dev, st_ino)`)._"
                )
                lines.append("")

                wts_notes: list[str] = []
                for s_label, s_obj, s_ok in (
                    ("`cargo`", c, c_ok),
                    (f"`forge {base_label}`", b, b_ok),
                    (f"`forge {head_label}`", h, h_ok),
                ):
                    if not s_ok and s_obj.get("error"):
                        wts_notes.append(f"- **{s_label} failed:** {escape_md_cell(s_obj.get('error'))}")
                    fb_warn = s_obj.get("forge_fallback_warnings") or {}
                    by_sc = fb_warn.get("by_scenario") or {}
                    if by_sc:
                        sc_list = ", ".join(
                            f"{fmt_md_code(k)} ({v.get('count', 0)})" for k, v in by_sc.items()
                        )
                        wts_notes.append(f"- **{s_label} LLVM fallback warnings:** {sc_list}")
                if wts_notes:
                    lines.extend(wts_notes)
                    lines.append("")

        # 4. top500
        top = suites.get("top500")
        if top:
            lines.append("### Top Crates (`top500`)")
            lines.append("")
            if top.get("status") == "skipped":
                lines.append(f"_Skipped: {escape_md_cell(top.get('reason', 'unavailable'))}_")
                lines.append("")
            elif top.get("status") == "error":
                lines.append(f"_Error: {escape_md_cell(top.get('error', 'unexpected error'))}_")
                lines.append("")
            else:
                if top.get("budget_exhausted"):
                    lines.append("_Note: One or more shards reached their soft time budget; partial results are included below._")
                    lines.append("")
                s = top.get("summary") or aggregate_top500_results(top.get("crates", []))
                baseline_stats = s["baseline"]
                hs = s["head"]
                lines.append(f"| Metric | `forge {base_label}` | `forge {head_label}` |")
                lines.append("|---|---:|---:|")
                lines.append(f"| Crates tested (host-compatible / skipped) | {s['total_tested']} ({s['host_compatible']} / {s['skipped_host']}) | {s['total_tested']} ({s['host_compatible']} / {s['skipped_host']}) |")
                lines.append(f"| Pass rate | {baseline_stats['passed']}/{s['host_compatible']} ({baseline_stats['pass_rate_pct']:.2f}%) | {hs['passed']}/{s['host_compatible']} ({hs['pass_rate_pct']:.2f}%) |")
                lines.append(f"| Zero-fallback passes | {baseline_stats['zero_fallback_passed']} | {hs['zero_fallback_passed']} |")
                lines.append(f"| Total LLVM fallbacks | {baseline_stats['total_fallbacks']} | {hs['total_fallbacks']} |")
                agg_cargo = f"{s['aggregate_speedup_vs_cargo']:.2f}x" if s.get("aggregate_speedup_vs_cargo") else "-"
                agg_base = f"{s['aggregate_speedup_vs_baseline']:.2f}x" if s.get("aggregate_speedup_vs_baseline") else "-"
                med_base = f"{s['median_speedup_vs_baseline']:.2f}x" if s.get("median_speedup_vs_baseline") else "-"
                lines.append(
                    f"| Aggregate speedup vs `cargo` | {_fmt_speedup(s.get('cargo_total_wall_s'), s.get('baseline_total_wall_s'))} | "
                    f"{agg_cargo} |"
                )
                lines.append(
                    f"| Aggregate / median speedup (`{head_label}` vs `{base_label}`) | - | "
                    f"{agg_base} / {med_base} |"
                )
                lines.append("")

                if s.get("regressed"):
                    lines.append(f"#### :warning: Regressed Crates ({len(s['regressed'])})")
                    lines.append("")
                    lines.append("| Rank | Crate | Version | Kind | Detail |")
                    lines.append("|---:|---|---|---|---|")
                    for reg in s["regressed"]:
                        lines.append(
                            f"| {escape_md_cell(reg.get('rank') or '-')} | {fmt_md_code(reg.get('name'))} | "
                            f"{fmt_md_code(reg.get('version'))} | {fmt_md_code(reg.get('kind'))} | "
                            f"{escape_md_cell(reg.get('error') or '')} |"
                        )
                    lines.append("")

                if s.get("newly_fixed"):
                    fixed_str = ", ".join(fmt_md_code(f"{x['name']}@{x['version']}") for x in s["newly_fixed"][:30])
                    lines.append(f"**Newly fixed builds ({len(s['newly_fixed'])}):** {fixed_str}")
                    lines.append("")

                if s.get("fallback_fixed"):
                    fb_str = ", ".join(
                        f"{fmt_md_code(x['name'])} ({x['baseline_fallbacks']}->{x['head_fallbacks']})"
                        for x in s["fallback_fixed"][:30]
                    )
                    lines.append(f"**Fallbacks eliminated ({len(s['fallback_fixed'])}):** {fb_str}")
                    lines.append("")

    raw_md = "\n".join(lines).rstrip() + "\n"
    return _cap_markdown_bytes(raw_md, max_bytes=max_bytes)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified 3-way Forge benchmark runner (cargo vs forge <baseline> vs forge <head>).",
    )
    ap.add_argument("--only", "--suites", dest="suites", default="all", help="Comma-separated suites: programs,kernels,synbench,realworld,shopify,laravel,laravel-rust (opt-in),freya,ripgrep,typst,poquelin,worktree-stress,top500 (or groups: all,core,external,rust-apps)")
    ap.add_argument("--fast", action="store_true", help="Shorthand for --only programs,kernels,synbench,realworld")
    ap.add_argument(
        "--shopify-profiles",
        default=",".join(DEFAULT_SHOPIFY_PROFILES),
        help=(
            f"Comma-separated Shopify wasm32-wasip1 profiles "
            f"(default: {','.join(DEFAULT_SHOPIFY_PROFILES)}; Forge-only: {','.join(SHOPIFY_STD_PROFILES)})"
        ),
    )
    ap.add_argument("--baseline", default="", help="Baseline git ref (default: auto-detected latest semver tag)")
    ap.add_argument("--head", default="HEAD", help="Head git ref (default: HEAD)")
    ap.add_argument("--ref", default="", help="Git ref to build when using --build-only-to (defaults to --head / HEAD)")
    ap.add_argument("--baseline-bin-dir", default="", help="Prebuilt baseline Forge artifacts directory")
    ap.add_argument("--head-bin-dir", default="", help="Prebuilt head Forge artifacts directory")
    ap.add_argument("--require-stage2-pgo", action="store_true", help="Verify CI builds before measuring or merging")
    ap.add_argument("--build-only-to", default="", help="Build forge CLI + plugins into directory and write manifest.json, then exit")
    ap.add_argument("--extra-toolchains", default="", help="Comma-separated extra toolchains to build plugins for (e.g. 1.101.0)")
    ap.add_argument("--toolchain", default="", help="Primary toolchain (default: parsed from rust-toolchain.toml)")
    ap.add_argument("--stable-toolchain", default=DEFAULT_STABLE_TOOLCHAIN, help=f"Stable toolchain for laravel/laravel-rust/freya/ripgrep/typst/poquelin (default: {DEFAULT_STABLE_TOOLCHAIN})")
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
    ap.add_argument("--laravel-rust-dir", default="", help="Optional checkout of laravel/laravel-framework-benchmarking-2026")
    ap.add_argument("--laravel-rust-ref", default=DEFAULT_LARAVEL_RUST_REF, help=f"Chirper benchmark git ref (default: {DEFAULT_LARAVEL_RUST_REF[:12]})")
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


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    max_regression_pct = validate_max_regression_pct(args.max_regression)
    max_ir_regression_pct = validate_max_regression_pct(args.max_ir_regression)
    noise_floor_ms = validate_noise_floor_ms(args.noise_floor_ms)
    noise_floor_s = noise_floor_ms / 1000.0
    cachegrind_mode = validate_cachegrind_mode(args.cachegrind)

    # Mode 1: Merge existing JSON outputs into unified JSON + Markdown.
    if args.merge:
        files = discover_merge_files(args.merge)
        expected = None
        if args.require_stage2_pgo:
            expected = {}
            for name in ("STAGE2_LINUX", "STAGE2_MACOS"):
                if os.environ.get(name):
                    expected.update(json.loads(os.environ[name]))
        combined = merge_reports(
            files,
            expected_stage2=expected,
            max_regression_pct=max_regression_pct,
            max_ir_regression_pct=max_ir_regression_pct,
            abs_noise_floor_s=noise_floor_s,
        )
        md = render_markdown(combined)
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        if args.markdown_out:
            out_m = Path(args.markdown_out)
            out_m.parent.mkdir(parents=True, exist_ok=True)
            out_m.write_text(md, encoding="utf-8")
        print(md)
        if args.fail_on_regression and _has_blocking_regressions(combined.get("regressions")):
            return 2
        return 0

    work_dir = Path(tempfile.mkdtemp(prefix="forge-bench-")).resolve()
    os.chmod(work_dir, 0o700)
    try:
        explicit_tc = validate_toolchain(args.toolchain) if args.toolchain else None
        primary_tc = explicit_tc or parse_rust_toolchain_toml(ROOT)
        stable_tc = validate_toolchain(args.stable_toolchain)

        if args.require_stage2_pgo and (args.build_only_to or not args.baseline_bin_dir or not args.head_bin_dir):
            raise ValueError("--require-stage2-pgo requires both prebuilt directories")

        # Mode 2: Local build-only stage.
        if args.build_only_to:
            target_ref = validate_git_ref(args.ref or args.head or "HEAD")
            extra_tcs = [t.strip() for t in args.extra_toolchains.split(",") if t.strip()]
            manifest = build_forge_artifacts(
                ROOT,
                target_ref,
                Path(args.build_only_to),
                work_dir=work_dir,
                primary_toolchain=explicit_tc,
                fallback_toolchain=primary_tc,
                extra_toolchains=extra_tcs,
            )
            print(json.dumps(manifest, indent=2))
            return 0

        # Mode 3: Run selected benchmark suites.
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
        time_budget_s = args.time_budget if args.time_budget and args.time_budget > 0 else None

        comparison_tools: dict[str, Any] = {}
        precision_tools: dict[str, Any] = {}
        blaze_bin_path: Path | None = None
        blaze_seed_home: Path | None = None
        blaze_error: str | None = None
        probe_env = clean_base_env()
        cachegrind_cfg: dict[str, Any] | None = None
        if any(s in suites for s in FAST_SUITES):
            cachegrind_cfg = detect_cachegrind(
                probe_env,
                mode=cachegrind_mode,
                timeout_s=max(1, int(args.cachegrind_timeout)),
            )
            precision_tools["cachegrind"] = {
                "available": bool(cachegrind_cfg["available"]),
                "mode": cachegrind_cfg["mode"],
                "version": cachegrind_cfg.get("version"),
                "cache_sim_disabled": bool(cachegrind_cfg.get("cache_sim_disabled")),
                "timeout_s": cachegrind_cfg.get("timeout_s"),
                **({"reason": cachegrind_cfg["reason"]} if cachegrind_cfg.get("reason") else {}),
            }
        if compare:
            if "cranelift" in compare:
                clif_avail, clif_err = is_cranelift_available(primary_tc, probe_env)
                comparison_tools["cranelift"] = {
                    "component": "rustc-codegen-cranelift-preview",
                    "toolchain": primary_tc,
                    "version": probe_rustc_version(primary_tc, probe_env),
                    "available": clif_avail,
                    **({"error": clif_err} if clif_err else {}),
                }
            if "blaze" in compare:
                blaze_bin_path = resolve_blaze_bin(args.blaze_bin or None, probe_env)
                if blaze_bin_path is None:
                    blaze_error = (
                        f"--blaze-bin {args.blaze_bin!r} not found or not executable"
                        if args.blaze_bin
                        else "blaze binary not found on PATH"
                    )
                    comparison_tools["blaze"] = {
                        "version": None,
                        "mode": "jit",
                        "available": False,
                        "error": blaze_error,
                    }
                else:
                    blaze_seed_home, blaze_ver, blaze_error = prepare_blaze_seed_home(
                        blaze_bin_path, work_dir, probe_env
                    )
                    comparison_tools["blaze"] = {
                        "version": blaze_ver,
                        "mode": "jit",
                        "available": blaze_seed_home is not None,
                        **({"error": blaze_error} if blaze_error else {}),
                    }

        needs_stable = needs_stable_toolchain(suites)
        extra_tcs = [t.strip() for t in args.extra_toolchains.split(",") if t.strip()]
        if needs_stable and stable_tc not in extra_tcs and stable_tc != primary_tc:
            extra_tcs.append(stable_tc)

        if args.baseline_bin_dir:
            baseline_bundle = load_prebuilt_bundle(Path(args.baseline_bin_dir))
            baseline_ref = (
                validate_git_ref(args.baseline)
                if args.baseline
                else (baseline_bundle["manifest"].get("ref") or "baseline")
            )
        else:
            baseline_ref = validate_git_ref(args.baseline) if args.baseline else detect_latest_semver_tag(ROOT)
            b_dir = work_dir / "prebuilt-baseline"
            base_extra_tcs = list(dict.fromkeys([*extra_tcs, primary_tc]))
            build_forge_artifacts(
                ROOT,
                baseline_ref,
                b_dir,
                work_dir=work_dir,
                primary_toolchain=explicit_tc,
                fallback_toolchain=primary_tc,
                extra_toolchains=base_extra_tcs,
            )
            baseline_bundle = load_prebuilt_bundle(b_dir)

        if args.head_bin_dir:
            head_bundle = load_prebuilt_bundle(Path(args.head_bin_dir))
            head_ref = (
                validate_git_ref(args.head)
                if (args.head and args.head != "HEAD")
                else (head_bundle["manifest"].get("ref") or "HEAD")
            )
        else:
            head_ref = validate_git_ref(args.head or "HEAD")
            h_dir = work_dir / "prebuilt-head"
            build_forge_artifacts(
                ROOT,
                head_ref,
                h_dir,
                work_dir=work_dir,
                primary_toolchain=explicit_tc,
                fallback_toolchain=primary_tc,
                extra_toolchains=extra_tcs,
            )
            head_bundle = load_prebuilt_bundle(h_dir)

        stage2 = None
        if args.require_stage2_pgo:
            required = [primary_tc, stable_tc] if needs_stable else [primary_tc]
            stage2 = {
                "baseline": verify_stage2_bundle(baseline_bundle, required),
                "head": verify_stage2_bundle(head_bundle, required),
            }

        suite_results: dict[str, Any] = {}

        def _run_suite_safe(suite_name: str, fn: Any) -> None:
            try:
                suite_results[suite_name] = fn()
            except Exception as exc:
                suite_results[suite_name] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if "programs" in suites:
            _run_suite_safe(
                "programs",
                lambda: run_programs_suite(
                    ROOT,
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    runtime_runs=args.runtime_runs,
                    compare=compare,
                    blaze_bin=blaze_bin_path,
                    blaze_seed_home=blaze_seed_home,
                    blaze_error=blaze_error,
                    cachegrind=cachegrind_cfg,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                ),
            )

        if "kernels" in suites:
            _run_suite_safe(
                "kernels",
                lambda: run_kernels_suite(
                    ROOT,
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    runtime_runs=args.runtime_runs,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                ),
            )

        if "synbench" in suites:
            def _run_synbench() -> dict[str, Any]:
                syn_input = prepare_synbench_input(ROOT, work_dir)
                return run_cargo_project_suite(
                    "synbench",
                    ROOT / "bench" / "compile" / "synbench",
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    binary_name="synbench",
                    leaf_rel_path="src/main.rs",
                    run_binary=True,
                    run_args=[str(syn_input)],
                    runtime_runs=args.runtime_runs,
                    compare=compare,
                    blaze_bin=blaze_bin_path,
                    blaze_seed_home=blaze_seed_home,
                    blaze_error=blaze_error,
                    cachegrind=cachegrind_cfg,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                )

            _run_suite_safe("synbench", _run_synbench)

        if "realworld" in suites:
            _run_suite_safe(
                "realworld",
                lambda: run_cargo_project_suite(
                    "realworld",
                    ROOT / "bench" / "realworld",
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    binary_name="realworld",
                    leaf_rel_path="src/main.rs",
                    run_binary=True,
                    run_args=[],
                    runtime_runs=args.runtime_runs,
                    compare=compare,
                    blaze_bin=blaze_bin_path,
                    blaze_seed_home=blaze_seed_home,
                    blaze_error=blaze_error,
                    cachegrind=cachegrind_cfg,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                ),
            )

        if "shopify" in suites:
            _run_suite_safe(
                "shopify",
                lambda: run_shopify_suite(
                    ROOT,
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    profiles=shopify_profiles,
                ),
            )

        if "laravel-rust" in suites:
            def _run_chirper() -> dict[str, Any]:
                repo, err = clone_or_use_repo(
                    LARAVEL_RUST_REPO_URL, args.laravel_rust_dir or None,
                    work_dir / "laravel-rust-origin", ref=args.laravel_rust_ref or None,
                )
                if not repo:
                    return {"status": "skipped", "reason": err}
                return run_cargo_project_suite(
                    "laravel-rust", repo / "laravel-rust", work_dir, stable_tc, baseline_bundle, head_bundle,
                    build_extra_args=["--locked"], binary_name="chirper-laravel-rust", leaf_rel_path="src/main.rs",
                    run_binary=False, runtime_runs=args.runtime_runs,
                )

            _run_suite_safe("laravel-rust", _run_chirper)

        if "laravel" in suites:
            def _run_laravel() -> dict[str, Any]:
                l_dir, l_err = clone_or_use_repo(
                    LARAVEL_REPO_URL,
                    args.laravel_dir or None,
                    work_dir / "laravel-origin",
                    ref=args.laravel_ref or None,
                )
                if not l_dir:
                    return {"status": "skipped", "reason": l_err}
                return run_cargo_project_suite(
                    "laravel",
                    l_dir,
                    work_dir,
                    stable_tc,
                    baseline_bundle,
                    head_bundle,
                    run_binary=False,
                    runtime_runs=args.runtime_runs,
                    compare=compare,
                    blaze_bin=blaze_bin_path,
                    blaze_seed_home=blaze_seed_home,
                    blaze_error=blaze_error,
                )

            _run_suite_safe("laravel", _run_laravel)

        if "freya" in suites:
            def _run_freya() -> dict[str, Any]:
                f_dir, f_err = clone_or_use_repo(
                    FREYA_REPO_URL,
                    args.freya_dir or None,
                    work_dir / "freya-origin",
                    ref=args.freya_ref or None,
                    recurse_submodules=True,
                )
                if not f_dir:
                    return {"status": "skipped", "reason": f_err}
                skia_env = prepare_skia_env(work_dir, args.skia_tarball or None)
                return run_cargo_project_suite(
                    "freya",
                    f_dir,
                    work_dir,
                    stable_tc,
                    baseline_bundle,
                    head_bundle,
                    build_extra_args=["--example", args.freya_example],
                    example_name=args.freya_example,
                    leaf_rel_path=f"examples/{args.freya_example}.rs",
                    run_binary=False,
                    extra_env=skia_env,
                    runtime_runs=args.runtime_runs,
                    compare=compare,
                    blaze_bin=blaze_bin_path,
                    blaze_seed_home=blaze_seed_home,
                    blaze_error=blaze_error,
                )

            _run_suite_safe("freya", _run_freya)

        if "ripgrep" in suites:
            def _run_ripgrep() -> dict[str, Any]:
                rg_dir, rg_err = clone_or_use_repo(
                    RIPGREP_REPO_URL,
                    args.ripgrep_dir or None,
                    work_dir / "ripgrep-origin",
                    ref=args.ripgrep_ref or None,
                )
                if not rg_dir:
                    return {"status": "skipped", "reason": rg_err}
                rg_fixture = prepare_ripgrep_fixture(work_dir)
                return run_cargo_project_suite(
                    "ripgrep",
                    rg_dir,
                    work_dir,
                    stable_tc,
                    baseline_bundle,
                    head_bundle,
                    build_extra_args=["--locked"],
                    binary_name="rg",
                    leaf_rel_path="crates/core/main.rs",
                    run_binary=True,
                    run_args=[
                        "--no-ignore",
                        "--no-config",
                        "--color",
                        "never",
                        "--threads",
                        "1",
                        "--sort",
                        "path",
                        "--count",
                        r"forge_[a-z]+_[0-9]{2,4}",
                        str(rg_fixture),
                    ],
                    runtime_runs=args.runtime_runs,
                    timeout=900,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                )

            _run_suite_safe("ripgrep", _run_ripgrep)

        if "typst" in suites:
            def _run_typst() -> dict[str, Any]:
                tp_dir, tp_err = clone_or_use_repo(
                    TYPST_REPO_URL,
                    args.typst_dir or None,
                    work_dir / "typst-origin",
                    ref=args.typst_ref or None,
                )
                if not tp_dir:
                    return {"status": "skipped", "reason": tp_err}
                tp_fixture = prepare_typst_fixture(work_dir)
                return run_cargo_project_suite(
                    "typst",
                    tp_dir,
                    work_dir,
                    stable_tc,
                    baseline_bundle,
                    head_bundle,
                    build_extra_args=["--locked", "-p", "typst-cli"],
                    binary_name="typst",
                    leaf_rel_path="crates/typst-cli/src/main.rs",
                    run_binary=True,
                    run_args=[
                        "compile",
                        "--format",
                        "svg",
                        "--creation-timestamp",
                        "0",
                        "--ignore-system-fonts",
                        "--jobs",
                        "1",
                        str(tp_fixture),
                        "-",
                    ],
                    runtime_runs=args.runtime_runs,
                    timeout=1200,
                    max_regression_pct=max_regression_pct,
                    abs_noise_floor_s=noise_floor_s,
                )

            _run_suite_safe("typst", _run_typst)

        if "poquelin" in suites:
            _run_suite_safe(
                "poquelin",
                lambda: run_poquelin_suite(
                    work_dir,
                    stable_tc,
                    baseline_bundle,
                    head_bundle,
                    poquelin_dir=args.poquelin_dir or None,
                    poquelin_ref=args.poquelin_ref or None,
                    noop_runs=args.poquelin_noop_runs,
                    edit_runs=args.poquelin_edit_runs,
                    test_edit_runs=args.poquelin_test_edit_runs,
                ),
            )

        if "worktree-stress" in suites:
            wts_cargo_args = shlex.split(args.worktree_stress_cargo_args)
            wts_sample_s = validate_rss_sample_ms(args.rss_sample_ms) / 1000.0
            _run_suite_safe(
                "worktree-stress",
                lambda: run_worktree_stress_suite(
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    stress_dir=args.worktree_stress_dir or None,
                    edit_rel_path=args.worktree_stress_edit_file or None,
                    worktree_count=args.worktree_stress_worktrees,
                    cargo_args=wts_cargo_args,
                    sample_interval_s=wts_sample_s,
                ),
            )

        if "top500" in suites:
            _run_suite_safe(
                "top500",
                lambda: run_top500_suite(
                    work_dir,
                    primary_tc,
                    baseline_bundle,
                    head_bundle,
                    top_n=args.top_crates,
                    shard=shard,
                    cache_path=Path(args.top_crates_cache) if args.top_crates_cache else None,
                    crate_timeout=args.crate_timeout,
                    resume_path=Path(args.resume) if args.resume else None,
                    time_budget_s=time_budget_s,
                ),
            )

        bm = baseline_bundle["manifest"]
        hm = head_bundle["manifest"]
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": {
                "os": platform.system(),
                "arch": platform.machine(),
                "target": host_target_triple(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
                **({"stage2_pgo": stage2} if stage2 else {}),
            },
            "refs": {
                "baseline": {
                    "label": bm.get("label") or baseline_ref,
                    "ref": bm.get("ref") or baseline_ref,
                    "sha": bm.get("git_sha"),
                    "tag": bm.get("tag"),
                    "target": bm.get("target"),
                    "toolchains": bm.get("toolchains", []),
                },
                "head": {
                    "label": hm.get("label") or head_ref,
                    "ref": hm.get("ref") or head_ref,
                    "sha": hm.get("git_sha"),
                    "tag": hm.get("tag"),
                    "target": hm.get("target"),
                    "toolchains": hm.get("toolchains", []),
                },
            },
            "config": {
                "suites": suites,
                "toolchain": primary_tc,
                "stable_toolchain": stable_tc,
                "runtime_runs": args.runtime_runs,
                "max_regression_pct": max_regression_pct,
                "max_ir_regression_pct": max_ir_regression_pct,
                "abs_noise_floor_ms": noise_floor_ms,
                **({"shopify_profiles": shopify_profiles} if shopify_profiles is not None else {}),
                **({"compare": compare} if compare else {}),
                **({"comparison_tools": comparison_tools} if comparison_tools else {}),
                **({"precision_tools": precision_tools} if precision_tools else {}),
            },
            "suites": suite_results,
        }
        regs, noisy = analyze_report_findings(
            report,
            max_regression_pct,
            max_ir_regression_pct=max_ir_regression_pct,
            abs_noise_floor_s=noise_floor_s,
        )
        report["regressions"] = regs
        if noisy:
            report["noisy_deltas"] = noisy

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
        if args.fail_on_regression and _has_blocking_regressions(report["regressions"]):
            return 2
        return 0
    finally:
        if args.keep:
            print(f"[forge-bench] kept temp workdir: {work_dir}", file=sys.stderr)
        else:
            freed = cleanup_directory(work_dir)
            print(
                f"[forge-bench] cleaned temp workdir {work_dir} (freed {format_bytes(freed)} / {freed} bytes)",
                file=sys.stderr,
            )


if __name__ == "__main__":
    raise SystemExit(main())
