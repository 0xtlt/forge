#!/usr/bin/env python3
"""Native Stage 2 PGO builds for benchmark.yml. Run from the checkout root."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

if __package__:
    from . import bench
else:
    import bench

# Only these two archives have been audited against the Stage 2 PGO release
# jobs (0xtlt/forge/actions/runs/51807395930). Pin the signed bytes and
# the commit so the baseline works in a checkout without tags.
RELEASE = "v0.2.4"
RELEASE_SHA = "8df6d5b6ec4eaeced5cf2ca24384caf62c3503e9"
LINUX = "x86_64-unknown-linux-gnu"
MACOS = "aarch64-apple-darwin"
ARCHIVE_SHA256 = {
    LINUX: "6b0e6654b2be9ce35cd112b078bda54972a7f4a0f5c24d34181b5aef10d503fd",
    MACOS: "8f32aa328b6c496d6c080b7b45c9a782bbd586f90020d67dc1e9c9fb363618e9",
}
SCRIPT = Path("scripts/release/build-stage2-pgo.sh")
DISPATCH_SUITES = ("all", "core", "shopify", "external", "rust-apps", "poquelin", "worktree-stress", "top500")


def output(key: str, value: str) -> None:
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
        fh.write(f"{key}={value}\n")


def resolve() -> None:
    suites = os.environ["INPUT_SUITES"]
    if suites not in DISPATCH_SUITES:
        raise ValueError(f"invalid suites input: {suites!r}")
    bench.validate_top_crates(int(os.environ["INPUT_TOP_CRATES"]))
    if bench.validate_max_regression_pct(float(os.environ["INPUT_MAX_REGRESSION_PCT"])) > 1000:
        raise ValueError("max_regression_pct must not exceed 1000")

    base = os.environ["INPUT_BASELINE_REF"].strip()
    if not base:
        try:
            base = bench.detect_latest_semver_tag(Path("."))
        except RuntimeError:  # Tagless mirror.
            base = RELEASE
    head = os.environ["INPUT_HEAD_REF"].strip() or "HEAD"
    baseline_sha = RELEASE_SHA if base == RELEASE else bench.resolve_git_sha(Path("."), base)
    head_sha = bench.resolve_git_sha(Path("."), head)
    print(f"Resolved baseline={baseline_sha}, head={head_sha}")
    output("baseline_sha", baseline_sha)
    output("head_sha", head_sha)
    output("baseline_checkout", "" if baseline_sha in (RELEASE_SHA, head_sha) else baseline_sha)


def toolchains(target: str, suites: str, nightly: str) -> list[str]:
    if target not in ARCHIVE_SHA256 or not re.fullmatch(r"nightly-\d{4}-\d{2}-\d{2}", nightly):
        raise ValueError(f"unsupported benchmark target or nightly: {target}, {nightly}")
    result = [nightly]
    if target == LINUX and bench.needs_stable_toolchain(bench.validate_suite_list(suites)):
        result.append(bench.DEFAULT_STABLE_TOOLCHAIN)
    return result


def unpack_release(archive: Path, target: str, out: Path, paths: list[str]) -> None:
    if bench.sha256_file(archive) != ARCHIVE_SHA256[target]:
        raise ValueError(f"SHA-256 mismatch for {archive.name}")
    with tarfile.open(archive, "r:gz") as tar:
        manifest = json.load(tar.extractfile("./manifest.json"))
        if (manifest["git_sha"], manifest["version"], manifest["channel"], manifest["target"]) != (
            RELEASE_SHA, RELEASE, "stable", target
        ):
            raise ValueError("incorrect Forge release manifest")
        for path in paths:
            source = Path(path)
            if path != "bin/forge":
                toolchain = source.parent.name
                if toolchain not in manifest["rustc_toolchains"]:
                    raise ValueError(f"{RELEASE} lacks {path}, choose a compatible source baseline_ref")
                # The primary backend sits directly under backend/ in a release.
                # Stage it under its exact toolchain like a source-built plugin.
                if toolchain == manifest["rustc_toolchain"]:
                    source = source.parent.parent / source.name
            member = tar.getmember(f"./{source}")
            if not member.isfile():
                raise ValueError(f"expected regular release file: {path}")
            with tar.extractfile(member) as src, (out / path).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def download_release(target: str, out: Path, paths: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / f"forge-{RELEASE}-{target}.tar.gz"
        url = f"https://github.com/0xtlt/forge/releases/download/{RELEASE}/{archive.name}"
        subprocess.run(
            ["curl", "--proto", "=https", "-fsSL", "--retry", "3", "--max-time", "300", "-o", str(archive), url],
            check=True,
        )
        unpack_release(archive, target, out, paths)


def run_pgo(src: Path, env: dict[str, str]) -> list[str]:
    """Record whole-program matches printed by the release script's PGO gate."""
    command = [str((src / SCRIPT).resolve())]
    matches = []
    with subprocess.Popen(command, cwd=src, env=env, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            match = re.match(r"pgo-gate: matched (\d+/\d+) fns ", line)
            if match:
                matches.append(match.group(1))
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    if len(matches) < (2 if env["BUILD_FORGE_BIN"] == "1" else 1):
        raise ValueError(f"missing Stage 2 PGO gate results for {env['TOOLCHAIN']}")
    return matches


def build_source(src: Path, sha: str, target: str, plugins: dict[str, str], out: Path) -> dict[str, list[str]]:
    if bench.resolve_git_sha(src, "HEAD") != sha:
        raise ValueError(f"checkout mismatch for {sha}")
    matches = {}
    for index, (tc, plugin) in enumerate(plugins.items()):
        # Match _build-release.yml: bootstrap LLVM is private to the script.
        # Only its final Stage 2-use files survive the PGO and smoke gates.
        with tempfile.TemporaryDirectory() as tmp:
            env = bench.clean_base_env({
                "TOOLCHAIN": tc, "TARGET": target, "OUT_DIR": tmp,
                "BUILD_FORGE_BIN": "1" if index == 0 else "0",
                "CARGO_INCREMENTAL": "0",
            })
            for name in ("WORK_DIR", "KEEP_WORK", "FORGE_BUILD_TAG", "FORGE_BUILD_CHANNEL", "FORGE_BUILD_SHA"):
                env.pop(name, None)
            if index == 0:
                env.update(FORGE_BUILD_TAG=f"bench-{sha[:12]}", FORGE_BUILD_CHANNEL="bench", FORGE_BUILD_SHA=sha)
            else:
                env["RUSTC_BOOTSTRAP"] = "1"
            print(f"Building Stage 2 PGO {sha} ({target}, {tc})", flush=True)
            matches[tc] = run_pgo(src, env)
            shutil.copyfile(Path(tmp) / Path(plugin).name, out / plugin)
            if index == 0:
                shutil.copyfile(Path(tmp) / "forge", out / "bin/forge")
    return matches


def stage(src: Path, sha: str, target: str, tcs: list[str], out: Path) -> dict:
    plugins = {tc: f"backend/{tc}/{bench.plugin_filename(target)}" for tc in tcs}
    paths = ["bin/forge", *plugins.values()]
    for path in paths:
        (out / path).parent.mkdir(parents=True, exist_ok=True)

    if sha == RELEASE_SHA:
        download_release(target, out, paths)
        source = {"source": RELEASE, "archive_sha256": ARCHIVE_SHA256[target]}
        tag = RELEASE
    else:
        matches = build_source(src, sha, target, plugins, out)
        source = {"source": SCRIPT.name, "script_sha256": bench.sha256_file(src / SCRIPT), "pgo_matches": matches}
        tag = None

    cli = out / "bin/forge"
    cli.chmod(0o755)
    version = subprocess.check_output([str(cli), "--forge-version"], text=True).splitlines()
    if not version or f"({sha[:12]}, " not in version[0] or f"host {target}" not in version:
        raise ValueError(f"wrong Forge commit or host: {version}")
    print(*version, sep="\n")
    evidence = {**source, "sha": sha, "sha256": {p: bench.sha256_file(out / p) for p in paths}}
    manifest = {
        "schema_version": bench.SCHEMA_VERSION, "ref": tag or sha, "label": tag or sha[:12],
        "git_sha": sha, "tag": tag, "target": target, "primary_toolchain": tcs[0],
        "toolchains": tcs, "forge_bin": "bin/forge", "plugins": plugins, "stage2_pgo": evidence,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return evidence


def build() -> None:
    target = os.environ["TARGET"]
    if target != bench.host_target_triple():
        raise ValueError(f"Stage 2 PGO requires a native {target} runner")
    nightly = bench.parse_rust_toolchain_toml(bench.ROOT)
    if os.environ["FORGE_TOOLCHAIN"] != nightly:
        raise ValueError("candidate checkout and staged harness disagree on the pinned nightly")
    tcs = toolchains(target, os.environ["INPUT_SUITES"], nightly)
    for tc in tcs[1:]:
        subprocess.run(
            ["rustup", "toolchain", "install", tc, "--profile", "minimal", "--component", "rustc-dev,llvm-tools,rust-src"],
            check=True,
        )

    base, head = os.environ["BASELINE_SHA"], os.environ["HEAD_SHA"]
    dist = Path("dist")
    dist.mkdir()
    base_src = Path(".") if base == head else Path("baseline-src")
    baseline = stage(base_src, base, target, tcs, dist / "baseline")
    if base == head:
        shutil.copytree(dist / "baseline", dist / "head")
        candidate = baseline
    else:
        candidate = stage(Path("."), head, target, tcs, dist / "head")
    # Keep a trusted copy outside the sandbox-produced JSON reports.
    output("provenance", json.dumps({target: {"baseline": baseline, "head": candidate}}))


if __name__ == "__main__":
    {"resolve": resolve, "build": build}[sys.argv[1]]()
