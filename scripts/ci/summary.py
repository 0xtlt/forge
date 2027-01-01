"""Merge results from all jobs without executing anything from the artifacts."""

from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
import shlex
import xml.etree.ElementTree as ET


def cell(value):
    text = " ".join(str(value).split())
    return "<code>" + html.escape(text).replace("|", "&#124;").replace("`", "&#96;") + "</code>"


def read(path):
    return path.read_text(encoding="utf-8", errors="replace").strip()


def excerpt(output):
    lines = re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines()
    start = next((i for i, line in enumerate(lines) if re.search(
        r"panicked|error(?:\[.*?\])?:|FAILED|FAIL  |assertion|differs", line
    )), max(0, len(lines) - 5))
    return " ".join(" ".join(lines[start:]).split())[:320]


def junit_failures(path, prefix):
    for case in ET.parse(path).iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        binary, name = case.get("classname", ""), case.get("name", "")
        details = "\n".join(filter(None, (
            case.findtext("system-err"), case.findtext("system-out"),
            problem.text, problem.get("message"), problem.get("type"),
        )))
        command = shlex.join([
            "scripts/ci/forge.sh", "nextest", "run", "--profile", "ci", "--no-fail-fast",
            *prefix, "-p", binary.split("::")[0], "-E", f"binary_id(={binary})", "--", "--exact", name,
        ])
        yield f"{binary} {name}", excerpt(details), command


def failures(folder):
    label = folder.name
    workspace = read(folder / "workspace") if (folder / "workspace").exists() else ""
    env = read(folder / "env") if (folder / "env").exists() else ""

    def local(cmd):
        invocation = (env + " " + cmd).strip()
        return invocation.replace(workspace + "/", '"$PWD"/') if workspace else invocation

    command = local(read(folder / "command"))
    output = read(folder / "output") if (folder / "output").exists() else ""
    xml = folder / "junit.xml"
    if xml.exists():
        try:
            rows = list(junit_failures(xml, ["--release"] if "release.tar.zst" in command else []))
            if rows:
                for name, message, repro in rows:
                    yield name, message, local(repro)
                return
        except ET.ParseError as error:
            yield label, f"Invalid JUnit: {error}", command
    # Cargo still runs rustdoc, stable libtests and the macOS C frontend.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    tests = re.findall(r"^test (.+?) \.\.\. FAILED\s*$", plain, re.M)
    if tests:
        for name in tests:
            section = plain.partition(f"---- {name} stdout ----")[2].split("\n---- ", 1)[0]
            yield name, excerpt(section or plain), command
        return
    if label == "clippy":
        errors = [line for line in plain.splitlines() if re.search(r": error(?:\[.+?\])?: ", line)]
        if errors:
            for error in errors:
                yield label, error, command
            return
    issues = list(re.finditer(r"^(?:FAIL\s+|FAIL: |ERROR: )(.+)$", plain, re.M))
    for i, issue in enumerate(issues):
        end = issues[i + 1].start() if i + 1 < len(issues) else len(plain)
        detail = plain[issue.end():end].strip()
        name = issue[1].replace(workspace + "/", "") if workspace else issue[1]
        yield f"{label} {name}", excerpt(detail) or name, command
    if not issues:
        yield label, excerpt(plain) or "No output captured", command


def render(root, jobs):
    errors, timings = [], []
    for path in sorted(root.glob("*/job")):
        try:
            os_name, target, job, shard, result = read(path).splitlines()
        except ValueError:
            errors.append((path.parent.name, "Invalid job metadata", read(path)[:320], ""))
            continue
        location = f"{os_name} / {target} / {job} / {shard}"
        failed = False
        for status in sorted(path.parent.glob("*/status")):
            try:
                code, duration = map(int, read(status).split())
                timings.append((location, status.parent.name, duration, "failed" if code else "passed"))
                if code:
                    failed = True
                    errors.extend((location, *row) for row in failures(status.parent))
            except (OSError, ValueError) as error:
                failed = True
                errors.append((location, status.parent.name, f"Incomplete result: {error}", ""))
        if not failed and result != "success":
            errors.append((location, result, "See setup or artifact steps in the job log", ""))
    failing_jobs = sum(job["conclusion"] in ("failure", "timed_out", "cancelled") for job in jobs)
    lines = [f"# CI results ({len(errors)} reported failures, {failing_jobs} unsuccessful jobs)", ""]
    if errors:
        lines.extend(["| OS / target / job / shard | Test or check | Error | Local reproduction |",
                      "| --- | --- | --- | --- |"])
        for row in errors:
            lines.append("| " + " | ".join(map(cell, row)) + " |")
    lines.extend(["", "## Jobs", "", "| Job | Result | Elapsed |", "| --- | --- | ---: |"])
    for job in jobs:
        if job["started_at"] and job["completed_at"]:
            elapsed = datetime.fromisoformat(job["completed_at"]) - datetime.fromisoformat(job["started_at"])
            lines.append(f"| {cell(job['name'])} | {cell(job['conclusion'])} | {elapsed.total_seconds():.0f}s |")
    lines.extend(["", "## Commands by shard", "", "| OS / target / job / shard | Command | Result | Elapsed |",
                  "| --- | --- | --- | ---: |"])
    for location, label, seconds, result in sorted(timings, key=lambda row: -row[2]):
        lines.append(f"| {cell(location)} | {cell(label)} | {result} | {seconds}s |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    jobs_file = Path("jobs.json")
    try:
        jobs = json.loads(read(jobs_file))
    except (OSError, json.JSONDecodeError):
        jobs = []
    report = render(Path("reports"), jobs)
    Path("summary.md").write_text(report, encoding="utf-8")
    # GitHub limits a step summary to 1 MiB. Always preserve the full table.
    if len(report.encode()) > 1024 * 1024:
        report = report.encode()[:1024 * 1024 - 256].decode(errors="ignore").rsplit("\n", 1)[0]
        report += "\n\nFull report in the ci-summary artifact.\n"
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(report)
