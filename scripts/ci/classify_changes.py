"""Narrow PR coverage only for complete diffs and isolated workspace crates."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


DOCS = re.compile(
    r"[^/]+\.md|(?:LICENSE|NOTICE)(?:-[a-zA-Z0-9-]+)?|docs/.+\.(?:md|svg|png)"
    r"|assets/brand/.+\.(?:svg|png)|\.github/(?:ISSUE_TEMPLATE|PULL_REQUEST_TEMPLATE)/.+\.md"
)

# These standalone packages have no CLI, release or backend tests. The macOS
# C frontend runs separately in build-tests. forge-std is bundled into the CLI.
# forge-tool/src/size/tests.rs exercises all three code generators on every
# host. The backend's LTO tests cross-compile and its source tests target wasm32.
CRATES_ONLY = {"forge-allocator", "forge-cc-native", "forge-std-json"}
SCOPED_CRATES = CRATES_ONLY | {"forge-tool"}


def isolated_crates():
    # The runner's stable Cargo can read manifests without installing rustc-dev.
    # Include every target, optional edge, dev and build dependency, even aliases.
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        env=dict(os.environ, RUSTUP_TOOLCHAIN="stable"),
    ))
    packages = data["packages"]
    if {p["id"] for p in packages} != set(data["workspace_members"]):
        return set()
    root = Path(data["workspace_root"]) / "crates"
    used = {d["name"] for p in packages for d in p["dependencies"]}
    # The CLI also includes sources directly, outside Cargo's dependency graph.
    used.update(p.name for p in (root / "forge-tool/bundle/crates").iterdir())
    return {
        p["name"] for p in packages
        if Path(p["manifest_path"]) == root / p["name"] / "Cargo.toml"
    } - used


def path_scope(path):
    if DOCS.fullmatch(path):
        return "docs_only"
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "crates" or parts[1] not in SCOPED_CRATES:
        return "full"
    # Manifests can change shared feature resolution even for a leaf package.
    if any(part in ("", ".", "..", ".cargo", "Cargo.toml", "Cargo.lock", "build.rs")
           or part.startswith("rust-toolchain") or "\\" in part for part in parts[2:]):
        return "full"
    return parts[1]


def classify(files, changed_paths):
    names, crates = set(), set()
    for file in files:
        name, old = file["filename"], file.get("previous_filename")
        scope = path_scope(name)
        if scope == "full" or name in names:
            return "full"
        names.add(name)
        if file.get("status") == "renamed" and not old:
            return "full"
        if old is not None:
            if path_scope(old) != scope:
                return "full"
            names.add(old)
        if scope != "docs_only":
            crates.add(scope)
    if not names or names != changed_paths or len(crates) > 1:
        return "full"
    if not crates:
        return "docs_only"
    crate = crates.pop()
    if crate not in isolated_crates():
        return "full"
    return "crates_only" if crate in CRATES_ONLY else "forge-tool"


def detect(event_name, event):
    if event_name != "pull_request":
        return "full"
    pr = event["pull_request"]
    count = pr["changed_files"]
    if type(count) is not int or not 1 <= count <= 3000:
        return "full"
    labels = pr["labels"]
    if not isinstance(labels, list) or any(label["name"].casefold() == "full-ci" for label in labels):
        return "full"

    url = f"repos/{os.environ['GITHUB_REPOSITORY']}/pulls/{pr['number']}/files?per_page=100"
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", url]))
    if not isinstance(pages, list) or not all(isinstance(page, list) for page in pages):
        return "full"
    files = [file for page in pages for file in page]
    if len(files) != count:
        return "full"
    # A new push can replace the API diff without changing the file count.
    # Disabling rename detection gives both paths from the actual merge tree.
    diff = subprocess.check_output([
        "git", "diff", "--name-only", "--no-renames", "-z", pr["base"]["sha"], "HEAD", "--",
    ])
    if not diff.endswith(b"\0"):
        return "full"
    return classify(files, set(diff[:-1].decode().split("\0")))


if __name__ == "__main__":
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        scope = detect(os.environ["GITHUB_EVENT_NAME"], event)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"::warning::Cannot verify changed files ({type(error).__name__}), running full CI", file=sys.stderr)
        scope = "full"
    print(f"scope={scope}")
