"""Select the official Rust suites and join their independent reports."""

import html
import json
import os
from pathlib import Path
import sys


def plan(suite, mode):
    if suite not in ("all", "core", "alloc", "std", "ui") or mode not in ("both", "default", "static"):
        raise ValueError("invalid rustc suite or UI mode")
    jobs = []
    if suite != "ui":
        name = "stdlib" if suite == "all" else suite
        jobs.append(dict(name=name, suite=name, mode="default"))
    if suite in ("all", "ui"):
        for variant in (("default", "static") if mode == "both" else (mode,)):
            jobs.append(dict(name=f"ui-{variant}", suite="ui", mode=variant))
    return jobs


def summary(jobs, folder, build, suites):
    header, rows, details = [], [], []
    status = [
        "## Jobs", "",
        "Build the plugin locally with "
        "`cargo build --release --locked -p rustc_codegen_forge --target-dir target-plugin`.", "",
        "| Job | Result | Duration | Reproduce |", "| --- | --- | ---: | --- |",
    ]
    errors = []
    if build != "success" or suites != "success":
        errors.append(f"Backend build: {build}. Suite jobs: {suites}.")
    for job in jobs:
        name = job["name"]
        expected = ["core", "alloc", "std"] if name == "stdlib" else [name]
        command = f"tests/run_rustc_suite.sh --suite {job['suite']}"
        if job["suite"] == "ui":
            command += f" --ui-mode {job['mode']}"
        try:
            state, seconds = (folder / f"{name}.status").read_text().split()
            duration = f"{int(seconds)} s"
        except (OSError, ValueError):
            state, duration = "missing", "-"
        status.append(f"| {name} | {state} | {duration} | `{command}` |")
        if state != "success":
            errors.append(f"{name}: job status {state}.")
        try:
            report = json.loads((folder / f"{name}.json").read_text())
            if header and header != report["header"]:
                errors.append(f"{name}: toolchain or target mismatch.")
                continue
            header = report["header"]
            rows.extend(report["rows"])
            details.extend(report["details"])
            for part in expected:
                if not report["counts"].get(part):
                    errors.append(f"{part}: incomplete report or no executed tests.")
                failures = report["failures"].get(part, [])
                if failures:
                    if job["suite"] != "ui":
                        errors.append(f"{part}: {len(failures)} failed tests.")
                    names = html.escape("\n".join(failures))
                    details.extend(["", f"<details><summary>{part}: {len(failures)} failures</summary>",
                                    "", f"<pre>{names}</pre>", "", "</details>", ""])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            errors.append(f"{name}: missing or invalid report.")
    if not header:
        header = ["# Official rustc & stdlib test suite results"]
    lines = header + rows + ["", "UI test failures are advisory. Incomplete runs and stdlib failures block CI.", ""]
    lines += status + [""] + [f"- **{error}**" for error in errors] + details
    return "\n".join(lines) + "\n", bool(errors)


def main():
    jobs = plan(os.environ["SUITE"], os.environ["UI_MODE"])
    if sys.argv[1] == "matrix":
        print(json.dumps({"include": jobs}))
        return 0
    report, failed = summary(jobs, Path("reports"), os.environ["BUILD_RESULT"], os.environ["SUITES_RESULT"])
    path = Path("rustc-tests-summary.md")
    path.write_text(report)
    # Keep every test name in the artifact even if GitHub's step limit is reached.
    if path.stat().st_size > 1_000_000:
        report = report.split("<details>", 1)[0] + "\nSee the rustc-tests-summary artifact for all failures.\n"
    sys.stdout.write(report)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
