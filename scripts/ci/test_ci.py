"""Regression tests for the CI runner and cross-platform failure summary."""

import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

import yaml

from scripts.ci.summary import render


HERE = Path(__file__).resolve().parent


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        root = HERE.parents[1] / ".github/workflows"
        self.jobs = yaml.safe_load((root / "ci.yml").read_text())["jobs"]
        self.platform = yaml.safe_load((root / "_ci-platform.yml").read_text())["jobs"]

    def test_required_contexts_and_independent_matrices(self):
        test = self.jobs["test"]
        self.assertEqual(test["name"], "test (${{ matrix.target }})")
        self.assertCountEqual(test["strategy"]["matrix"]["target"], [
            "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin",
        ])
        self.assertEqual(self.jobs["scripts"]["name"], "install.sh and workflow syntax")
        for job in [*self.jobs.values(), *self.platform.values()]:
            if "strategy" in job:
                self.assertIs(job["strategy"]["fail-fast"], False)

    def test_docs_filter_requires_complete_non_code_changes(self):
        step = self.jobs["changes"]["steps"][0]["run"]
        script = 'gh() { echo "$FILES"; }\n' + step
        cases = [
            ("README.md", "", "1", "false", "true"),
            ("docs/page.md", "docs/old.md", "1", "false", "true"),
            ("docs/page.md", "src/lib.rs", "1", "false", "false"),
            ("LICENSE-fixture.rs", "", "1", "false", "false"),
            ("docs/page.md", "", "2", "false", "false"),
            ("docs/page.md", "", "1", "true", "false"),
        ]
        for name, old, count, full, expected in cases:
            with self.subTest(name=name, old=old, count=count, full=full), tempfile.TemporaryDirectory() as temp:
                files = json.dumps([[dict(filename=name, previous_filename=old or None)]])
                env = dict(os.environ, FILES=files, COUNT=count, FULL=full, GITHUB_OUTPUT="out")
                subprocess.run(["bash", "-e", "-c", script], cwd=temp, env=env, check=True, capture_output=True)
                self.assertIn(f"docs_only={expected}", (Path(temp) / "out").read_text().splitlines())


class ReleasePartsTests(unittest.TestCase):
    def setUp(self):
        root = HERE.parents[1] / ".github/workflows"
        workflow = yaml.safe_load((root / "_build-release.yml").read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        jobs = workflow["jobs"]
        for job in jobs.values():
            self.assertIs(job["strategy"]["fail-fast"], False)
            self.assertIs(job["steps"][0]["with"]["persist-credentials"], False)
        build, package = jobs["build"], jobs["package"]
        matrix = build["strategy"]["matrix"]
        self.hosts, self.parts = matrix["host"], matrix["part"]
        self.assertEqual(self.hosts, package["strategy"]["matrix"]["host"])
        self.assertEqual(len(self.hosts), 4)
        self.assertEqual(len(self.parts), 4)
        self.assertFalse(build["steps"][-1]["with"]["name"].startswith("forge-"))
        upload = next(s for s in package["steps"] if s.get("uses") == "actions/upload-artifact@v4")
        self.assertEqual(upload["with"]["name"], "forge-${{ matrix.host.target }}")
        self.assertEqual(upload["with"]["path"], "dist/*.tar.gz")
        steps = {s.get("name"): s for s in build["steps"] + package["steps"]}
        self.stage = steps["Stage release part"]["run"]
        self.verify = steps["Check and assemble all four parts"]["run"]
        self.package = steps["Package"]["env"]

    def stage_parts(self, root, host):
        env = dict(os.environ, TARGET=host["target"], PLUGIN=host["plugin"], CLI=host["cli"],
                   TAG="v0.3.0", COMMIT="a" * 40, CHANNEL="stable", GITHUB_STEP_SUMMARY="summary")
        for part in self.parts:
            tc = part["toolchain"]
            folder = root / part["dir"] / "release"
            folder.mkdir(parents=True)
            (folder / host["plugin"]).write_bytes(b"\0" + tc.encode())
            (folder / host["cli"]).write_bytes(b"binary\0" + tc.encode())
            (folder / "test.fprof").write_bytes(b"must stay on the builder")
            subprocess.run(["bash", "-c", self.stage], cwd=root, check=True,
                           env=dict(env, COMPONENT=tc, BUILD_DIR=part["dir"]))
            (root / "part").rename(root / "parts" / f"release-part-{host['target']}-{tc}")
        return env

    def archive(self, root, env):
        # package.sh records the wall clock in the manifest and in tar headers.
        # Compare the complete member list, modes and payloads at a fixed time.
        (root / "date").write_text("#!/bin/sh\necho 2026-01-01T00:00:00Z\n")
        (root / "date").chmod(0o755)
        args = dict(self.package)
        gnu_tar = "GNU tar" in subprocess.check_output(["tar", "--version"], text=True)
        if gnu_tar:
            args["TAR_OPTIONS"] = "--mtime=@1767225600"
        args.update(env, GIT_SHA=env["COMMIT"], PATH=f"{root}:{env['PATH']}")
        result = subprocess.run([HERE.parent / "release/package.sh"], cwd=root, check=True,
                                env=args, text=True, capture_output=True)
        archive = Path(result.stdout.strip())
        self.assertEqual(archive.name, f"forge-{env['TAG']}-{env['TARGET']}.tar.gz")
        if gnu_tar:
            return archive.read_bytes()
        with tarfile.open(archive) as tar:
            return [(entry.name, entry.mode, tar.extractfile(entry).read()) for entry in tar]

    def test_round_trip_matches_packaging_directly_on_each_host(self):
        for host in self.hosts:
            with self.subTest(target=host["target"]), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                builder, consumer = root / "build", root / "package"
                (builder / "parts").mkdir(parents=True)
                consumer.mkdir()
                env = self.stage_parts(builder, host)
                (builder / "parts").rename(consumer / "parts")
                subprocess.run(["bash", "-c", self.verify], cwd=consumer, env=env, check=True)
                self.assertEqual(self.archive(builder, env), self.archive(consumer, env))
                self.assertEqual((consumer / "summary").read_text().count("Verified"), 4)

    def test_all_invalid_or_missing_parts_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "parts").mkdir()
            env = self.stage_parts(root, self.hosts[0])
            nightly, first, second, last = sorted((root / "parts").iterdir(), reverse=True)
            (nightly / env["CLI"]).write_bytes(b"corrupt")
            (first / "identity").write_text("different build")
            (second / env["PLUGIN"]).unlink()
            (last / "SHA256SUMS").unlink()
            result = subprocess.run(["bash", "-c", self.verify], cwd=root, env=env, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((root / "summary").read_text().count("Missing or invalid"), 4)


class RunnerTests(unittest.TestCase):
    def test_build_and_runtime_environments_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            forge = root / "bin/forge"
            forge.parent.mkdir()
            forge.write_text("""#!/usr/bin/env python3
import json, os, subprocess, sys
print(json.dumps(dict(os.environ)), flush=True)
runner = os.environ[os.environ["CI_FORGE_RUNNER_VAR"]]
sys.exit(subprocess.call([runner, sys.executable, "-c",
    "import json, os; print(json.dumps(dict(os.environ))); exit(17)"]))
""")
            forge.chmod(0o755)
            settings = {
                "FORGE_TOOLCHAIN": "1.101.0",
                "FORGE_BACKEND": "/a backend",
                "FORGE_STABLE_TOOLCHAIN": "1.100.1",
                "FORGE_STABLE_BACKEND": "/other",
                "FORGE_TEST_TRIPLE": "x86_64-pc-windows-msvc",
                "FORGE_TEST_CC": "clang --target=x86_64-pc-windows-msvc",
                "FORGE_TEST_CXX": "clang++ --target=x86_64-pc-windows-msvc",
            }
            env = dict(os.environ, **settings, CI_FORGE_HOME=temp,
                       CI_FORGE_BLOOD_BIN="/a compiler", CI_FORGE_STORE=str(root / "store"),
                       RUNNER_TEMP=temp, RUSTC_WRAPPER="wrapper", __FORGE_SESSION="test",
                       NEXTEST="1", OUT_DIR="/parent/build/output")
            # Compile the small runner outside the workspace with the host compiler.
            result = subprocess.run([HERE / "forge.sh", "test", "--no-fail-fast"],
                                    cwd=temp, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 17, result.stderr)
            build, runtime = map(json.loads, result.stdout.splitlines())
            for key, value in dict(settings, FORGE_BLOOD_BIN="/a compiler").items():
                self.assertNotIn(key, build)
                self.assertEqual(runtime[key], value)
            self.assertFalse(any(key.startswith(("CI_FORGE_", "__FORGE_")) for key in runtime))
            for key in ("FORGE_STORE", "FORGE_HOME", "FORGE_SCHEDULER",
                        "RUSTC_WRAPPER", "OUT_DIR", build["CI_FORGE_RUNNER_VAR"]):
                self.assertNotIn(key, runtime)
            self.assertEqual(runtime["PATH"], env["PATH"])

    def test_failed_compilers_do_not_stop_the_matrix(self):
        # xargs normally stops launching work when a child exits with 255.
        with tempfile.TemporaryDirectory() as temp:
            compiler = Path(temp) / "rustc"
            compiler.write_text('#!/bin/sh\necho call >> "$TMPDIR/calls"\nexit 255\n')
            compiler.chmod(0o755)
            for script, opts, calls in (("wasm", "0", 4), ("neon_structured", "0 1 2 3", 8)):
                with self.subTest(script=script):
                    log = Path(temp) / "calls"
                    log.write_text("")
                    env = dict(os.environ, RUSTC_BIN=str(compiler), JOBS="1", TMPDIR=temp,
                               OUT=str(Path(temp) / "out"), OPTS=opts, TARGET="x86_64-unknown-linux-gnu",
                               PROGRAMS="arith.rs semantics.rs")
                    result = subprocess.run([HERE.parents[1] / "tests" / f"run_{script}.sh"],
                                            env=env, text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(len(log.read_text().splitlines()), calls)
                    self.assertEqual(result.stderr.count("FAIL  "), 4)

    def test_nextest_must_produce_fresh_xml(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stale = root / "target/nextest/ci/junit.xml"
            stale.parent.mkdir(parents=True)
            stale.write_text("<testsuites/>")
            result = subprocess.run([HERE / "check.sh", "tests", "true", "nextest", "run", "--profile", "ci"],
                                    cwd=temp, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(stale.exists())
            self.assertIn("Missing nextest", (root / "ci-results/tests/output").read_text())


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def result(self, name, output="", xml=None):
        folder = self.root / name / name
        folder.mkdir(parents=True)
        (folder.parent / "job").write_text(f"Linux\nx86_64\n{name}\n1/2\nfailure\n")
        (folder / "command").write_text(f"run {name}")
        (folder / "status").write_text("1 42")
        (folder / "output").write_text(output)
        if xml is not None:
            (folder / "junit.xml").write_text(xml)
        return folder

    def test_all_failures_across_jobs(self):
        result = self.result("tests", xml="""
          <testsuites>
            <testsuite><testcase name="passes" classname="p"/>
              <testcase name="one" classname="p::a">
                <failure/><system-err>panic | &lt;tag&gt;</system-err>
              </testcase></testsuite>
            <testsuite><testcase name="two" classname="p::b">
              <error message="timeout"/></testcase></testsuite>
          </testsuites>""")
        (result / "command").write_text("nextest run --archive-file release.tar.zst")
        (result / "workspace").write_text("/runner/repo")
        (result / "env").write_text("FORGE_BACKEND=/runner/repo/plugin")
        self.result("clippy", "a.rs:1:2: error: first warning\nb.rs:1:2: error: second warning\n")
        self.result("wasm", "FAIL  arith O0\nerror: bad result\nFAIL  matmul O3\n")
        self.result("docs", "test foo (line 1) ... FAILED\ntest bar ... FAILED\n")
        report = render(self.root, [])
        self.assertIn("8 reported failures", report)
        self.assertNotIn("passes", report)
        self.assertNotIn("/runner/repo", report)
        for text in ["p::a one", "p::b two", "panic &#124; &lt;tag&gt;", "timeout",
                     "--release", "--exact one", "--exact two", "first warning", "second warning",
                     "arith O0", "bad result", "matmul O3", "foo (line 1)", "bar", "1/2", "42s"]:
            self.assertIn(text, report)

    def test_incomplete_upload_and_job_timings(self):
        (self.result("partial") / "status").write_text("1")
        self.result("good", "FAIL  still visible")
        report = render(self.root, [dict(name="runner", conclusion="failure",
                                        started_at="2026-01-01T00:00:00+00:00",
                                        completed_at="2026-01-01T00:01:07+00:00")])
        self.assertIn("Incomplete result", report)
        self.assertIn("still visible", report)
        self.assertIn("67s", report)

    def test_broken_report_does_not_hide_other_jobs(self):
        self.result("crashed", "runner terminated", "<testsuites>")
        self.result("independent", "another error")
        report = render(self.root, [])
        self.assertIn("Invalid JUnit", report)
        self.assertIn("runner terminated", report)
        self.assertIn("another error", report)


if __name__ == "__main__":
    unittest.main()
