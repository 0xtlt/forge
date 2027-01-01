"""Regression tests for the CI runner and cross-platform failure summary."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.ci import classify_changes as changes, rustc_tests
from scripts.ci.summary import render


HERE = Path(__file__).resolve().parent


class ChangeTests(unittest.TestCase):
    def scope(self, *paths):
        return changes.classify([dict(filename=path) for path in paths], set(paths))

    def test_docs_allowlist(self):
        self.assertEqual(self.scope(
            "README.md", "LICENSE", "LICENSE-MIT", "NOTICE-foo-2", "docs/page.md",
            "docs/topic/a.svg", "docs/screen.png", "assets/brand/a.png", "assets/brand/icon.svg",
            ".github/ISSUE_TEMPLATE/bug.md", ".github/PULL_REQUEST_TEMPLATE/fix.md",
        ), "docs_only")
        for path in ("LICENSE-fixture.rs", "docs/test.sh", "docs/diagram.svg.txt",
                     "README.md\n", "assets/brand/script.js", ".github/other/file.md"):
            with self.subTest(path=path):
                self.assertEqual(self.scope("README.md", path), "full")

    def test_single_crate_with_or_without_docs(self):
        for crate, expected in [
            ("forge-tool", "forge-tool"), ("forge-cc-native", "crates_only"),
            ("forge-std-json", "crates_only"), ("forge-allocator", "crates_only"),
            ("forge-x86_64", "full"), ("forge-aarch64", "full"), ("forge-wasm", "full"),
            ("forge-std", "full"), ("forge-allocator-abi", "full"),
        ]:
            with self.subTest(crate=crate):
                src = f"crates/{crate}/src/lib.rs"
                self.assertEqual(self.scope(src), expected)
                self.assertEqual(self.scope("README.md", src, f"crates/{crate}/tests/a.rs"), expected)

    def test_unknown_mixed_and_build_inputs_require_full_coverage(self):
        for path in (
            "Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
            ".github/workflows/ci.yml", "scripts/ci/shard.sh", "tests/run_wasm.sh",
            "crates/forge-tool/Cargo.toml", "crates/forge-tool/build.rs",
            "crates/forge-tool/.cargo/config.toml", "crates/forge-toolbox/src/main.rs",
            "crates/forge-tool/../forge/src/lib.rs", "crates/forge-tool/",
            *(f"crates/{name}/src/lib.rs" for name in (
                "forge", "forge-ir", "forge-opt", "forge-codegen", "forge-llvm-ir",
                "forge-object", "forge-lto", "rustc_codegen_forge", "forge-iface", "new",
            )),
        ):
            with self.subTest(path=path):
                self.assertEqual(self.scope(path), "full")
                self.assertEqual(self.scope("crates/forge-tool/src/main.rs", path), "full")
        self.assertEqual(self.scope("crates/forge-allocator/src/lib.rs", "crates/forge-std-json/src/lib.rs"), "full")
        self.assertEqual(self.scope("crates/forge-tool/tests/a.rs", "crates/forge-cc-native/src/main.rs"), "full")

    def test_both_sides_of_renames(self):
        tool = "crates/forge-tool/src/a.rs"
        for old, new, expected in [
            ("docs/old.md", "docs/new.md", "docs_only"),
            (tool, "crates/forge-tool/src/b.rs", "forge-tool"),
            ("crates/forge-ir/src/lib.rs", tool, "full"),
            ("crates/forge-allocator/src/lib.rs", "crates/forge-std-json/src/lib.rs", "full"),
            ("src/lib.rs", "docs/page.md", "full"), (tool, "docs/page.md", "full"),
            ("docs/page.md", tool, "full"), ("Cargo.toml", "README.md", "full"),
        ]:
            with self.subTest(old=old, new=new):
                file = dict(filename=new, previous_filename=old, status="renamed")
                self.assertEqual(changes.classify([file], {old, new}), expected)
        self.assertEqual(changes.classify([dict(filename=tool, status="renamed")], {tool}), "full")

    def test_scoped_packages_have_no_workspace_consumers(self):
        # Check the real graph on every PR, even ones that already run full CI.
        leaves = changes.isolated_crates()
        self.assertLessEqual(changes.SCOPED_CRATES, leaves)
        self.assertTrue(leaves.isdisjoint({"forge-std", "forge-x86_64", "forge-aarch64", "forge-wasm"}))
        with patch.object(changes, "isolated_crates", return_value=set()):
            for crate in changes.SCOPED_CRATES:
                self.assertEqual(self.scope(f"crates/{crate}/src/lib.rs"), "full")

    def test_target_specific_aliased_and_optional_edges_block_skips(self):
        root = HERE.parents[1]
        packages = [
            dict(name=name, id=name, dependencies=[], manifest_path=str(root / "crates" / name / "Cargo.toml"))
            for name in ("forge", "forge-tool", "forge-allocator", "forge-std-json")
        ]
        packages[0]["dependencies"] = [
            dict(name="forge-tool", kind="dev", rename="cli"),
            dict(name="forge-allocator", kind=None, optional=True),
            dict(name="forge-std-json", kind="build", target="cfg(windows)"),
        ]
        data = dict(workspace_root=str(root), packages=packages, workspace_members=[p["id"] for p in packages])
        with patch("subprocess.check_output", return_value=json.dumps(data)):
            self.assertEqual(changes.isolated_crates(), {"forge"})

    def test_forced_runs_and_unusable_counts_do_not_query_the_api(self):
        with patch("subprocess.check_output") as query:
            for event in ("push", "schedule", "merge_group", "workflow_dispatch", "other"):
                with self.subTest(event=event):
                    self.assertEqual(changes.detect(event, {}), "full")
            for count in (None, 0, -1, "1", True, 3001):
                self.assertEqual(changes.detect("pull_request", {"pull_request": dict(changed_files=count)}), "full")
            for label in ("full-ci", "Full-CI"):
                pr = dict(changed_files=1, labels=[dict(name="bug"), dict(name=label)])
                self.assertEqual(changes.detect("pull_request", {"pull_request": pr}), "full")
            query.assert_not_called()

    @patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo")
    def test_paginated_api_must_match_the_merge_tree(self):
        names = [f"docs/{i}.md" for i in range(3000)]
        pages = [[dict(filename=name) for name in names[i:i + 100]] for i in range(0, len(names), 100)]
        pr = dict(number=42, changed_files=len(names), labels=[dict(name="perf")], base=dict(sha="base"))
        with patch("subprocess.check_output", side_effect=[json.dumps(pages), "\0".join(names + [""]).encode()]) as run:
            self.assertEqual(changes.detect("pull_request", {"pull_request": pr}), "docs_only")
            self.assertEqual(run.call_args_list[0].args[0], [
                "gh", "api", "--paginate", "--slurp", "repos/owner/repo/pulls/42/files?per_page=100",
            ])
            self.assertEqual(run.call_args_list[1].args[0], [
                "git", "diff", "--name-only", "--no-renames", "-z", "base", "HEAD", "--",
            ])
        for response, count, diff in [
            ([], 1, b""), (pages[:1], 101, b""), (pages[:1], 99, b""),
            ([[dict(filename="README.md")]], 1, b"Cargo.lock\0"),
            ([[dict(filename="README.md")]], 1, b"README.md\0Cargo.lock"),
            ([{}, [dict(filename="README.md")]], 1, b"README.md\0"),
            ([[dict(filename="README.md")] * 2], 2, b"README.md\0"),
        ]:
            with self.subTest(count=count), patch("subprocess.check_output", side_effect=[json.dumps(response), diff]):
                pr["changed_files"] = count
                self.assertEqual(changes.detect("pull_request", {"pull_request": pr}), "full")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        root = HERE.parents[1] / ".github/workflows"
        self.workflow = yaml.safe_load((root / "ci.yml").read_text())
        self.triggers = self.workflow[True]  # PyYAML parses the key "on" as a boolean.
        self.jobs = self.workflow["jobs"]
        self.platform = yaml.safe_load((root / "_ci-platform.yml").read_text())["jobs"]

    def evaluate(self, expression, event, *, ref="refs/heads/main", number=None, run_id=1, labels=()):
        # These rules use || to select the first truthy alternative and && to guard its value.
        self.assertTrue(expression.startswith("${{") and expression.endswith("}}"), expression)
        labels = {label.casefold() for label in labels}
        values = {
            **{f"github.event_name == '{name}'": event == name for name in self.triggers},
            "github.ref == 'refs/heads/main'": ref == "refs/heads/main",
            "github.ref": ref,
            "github.event.pull_request.number": number,
            "format('run-{0}', github.run_id)": f"run-{run_id}",
            "contains(github.event.pull_request.labels.*.name, 'full-ci')": "full-ci" in labels,
        }
        for alternative in expression[3:-2].split("||"):
            terms = [values[term.strip()] for term in alternative.split("&&")]
            if all(terms):
                return terms[-1]
        return False

    def concurrency(self, event, **context):
        policy = self.workflow["concurrency"]
        prefix = "ci-${{ github.workflow }}-"
        self.assertTrue(policy["group"].startswith(prefix))
        group = self.evaluate(policy["group"][len(prefix):], event, **context)
        cancel = self.evaluate(policy["cancel-in-progress"], event, **context)
        return group, cancel

    def test_label_changes_never_enter_pr_concurrency(self):
        self.assertEqual(self.triggers["pull_request"], {"types": ["opened", "synchronize", "reopened"]})
        for number, labels in [(42, []), (43, ["full-ci"])]:
            with self.subTest(number=number, labels=labels):
                ref = f"refs/pull/{number}/merge"
                result = self.concurrency("pull_request", ref=ref, number=number, labels=labels)
                self.assertEqual(result, (number, True))

    def test_main_pushes_only_cancel_superseded_main_pushes(self):
        self.assertEqual(self.triggers["push"], {"branches": ["main"]})
        for run_id in (101, 102):
            self.assertEqual(self.concurrency("push", run_id=run_id), ("refs/heads/main", True))
        for event in ("schedule", "workflow_dispatch", "merge_group", "other"):
            with self.subTest(event=event):
                for run_id in (103, 104):
                    self.assertEqual(self.concurrency(event, run_id=run_id), (f"run-{run_id}", False))
        self.assertEqual(self.concurrency("push", ref="refs/heads/topic"), ("run-1", False))

    def test_daily_schedule(self):
        self.assertEqual(self.triggers["schedule"], [{"cron": "0 4 * * *"}])

    def test_all_jobs_do_not_imply_the_full_matrix(self):
        full = self.jobs["unix"]["with"]["full"]
        self.assertNotIn("scope", full)
        for event, labels, expected in [
            ("pull_request", [], False),
            ("pull_request", ["bug"], False),
            ("pull_request", ["no-full-ci"], False),
            ("pull_request", ["bug", "full-ci"], True),
            ("pull_request", ["Full-CI"], True),
            ("push", [], False),
            ("schedule", [], True),
            ("merge_group", [], True),
            ("workflow_dispatch", [], True),
        ]:
            with self.subTest(event=event, labels=labels):
                self.assertIn(event, self.triggers)
                self.assertIs(self.evaluate(full, event, labels=labels), expected)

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

    def test_build_steps_share_the_test_profile(self):
        key = "CARGO_PROFILE_TEST_DEBUG"
        for job in (self.platform["build-tests"], self.jobs["windows-jobs"]):
            self.assertEqual(job["env"][key], "line-tables-only")
            for step in job["steps"]:
                self.assertNotIn(key, step.get("env", {}))

    def test_macos_workers_cover_each_shard_once(self):
        with tempfile.TemporaryDirectory() as temp:
            check = Path(temp) / "scripts/ci/check.sh"
            check.parent.mkdir(parents=True)
            check.write_text('#!/bin/sh\necho "$@"\n')
            check.chmod(0o755)

            def commands(worker):
                return subprocess.check_output([HERE / "shard.sh", worker], cwd=temp, text=True).splitlines()

            mac = {worker: commands(worker) for worker in ("mac-hub", "mac-go", "mac-swift")}
            shards = ["hub", "go", "swift", "blood", "zig", "rest", "crates-1", "crates-2"]
            self.assertCountEqual([cmd for group in mac.values() for cmd in group],
                                  [cmd for shard in shards for cmd in commands(shard)])
            blood = next(step for step in self.platform["test-tool"]["steps"]
                         if "CI_FORGE_BLOOD_BIN=" in step.get("run", ""))
            workers = [name for name, group in mac.items()
                       if any(cmd.startswith(("blood ", "hub ")) for cmd in group)]
            self.assertEqual(
                set(blood["if"].split(" || ")),
                {f"matrix.shard == '{worker}'" for worker in workers},
            )

    def test_filter_step_falls_back_to_full_on_errors(self):
        job = self.jobs["changes"]
        checkout, step = job["steps"]
        self.assertEqual(checkout["with"]["fetch-depth"], 2)
        self.assertIs(checkout["with"]["persist-credentials"], False)
        self.assertTrue(checkout["continue-on-error"] and step["continue-on-error"])
        self.assertIn("|| 'full'", job["outputs"]["scope"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, script in {
                "gh": 'echo "$FILES"; exit "$GH_EXIT"',
                "git": r'''if [ "$2" = --quiet ]; then exit "$FILTER_CHANGED"; fi
printf '%s\0' "$FILE"; exit "$GIT_EXIT"''',
                "cargo": "exit 1",
            }.items():
                tool = root / name
                tool.write_text("#!/bin/sh\n" + script + "\n")
                tool.chmod(0o755)
            pr = dict(number=1, base=dict(sha="base"), labels=[], changed_files=1)
            (root / "event").write_text(json.dumps({"pull_request": pr}))
            for path, gh_exit, git_exit, edited, expected in [
                ("README.md", "0", "0", "0", "docs_only"),
                ("README.md", "0", "0", "1", None),
                ("README.md", "1", "0", "0", "full"),
                ("README.md", "0", "1", "0", "full"),
                ("crates/forge-tool/src/main.rs", "0", "0", "0", "full"),
                ("", "0", "0", "0", "full"),
            ]:
                with self.subTest(path=path, gh_exit=gh_exit, git_exit=git_exit, edited=edited):
                    out = root / "output"
                    out.write_text("")
                    env = dict(os.environ, PATH=f"{temp}:{os.environ['PATH']}", GH_EXIT=gh_exit, GIT_EXIT=git_exit,
                               BASE="base", FILTER_CHANGED=edited,
                               FILE=path, FILES=json.dumps([[dict(filename=path)]]) if path else "bad json",
                               GITHUB_EVENT_NAME="pull_request", GITHUB_EVENT_PATH=str(root / "event"),
                               GITHUB_REPOSITORY="owner/repo", GITHUB_OUTPUT=str(out))
                    subprocess.run(["bash", "-e", "-c", step["run"]], cwd=HERE.parents[1],
                                   env=env, check=True, capture_output=True)
                    self.assertEqual(out.read_text().splitlines(), [f"scope={expected}"] if expected else [])

    def test_scoped_jobs_keep_the_archive_consumers_and_mac_partitions(self):
        self.assertNotIn("if", self.platform["clippy"])
        self.assertNotIn("if", self.platform["build-tests"])
        self.assertIn("inputs.scope != 'crates_only'", self.platform["test-tool"]["if"])
        crates = self.platform["test-crates"]["if"]
        self.assertIn("inputs.scope != 'forge-tool'", crates)
        self.assertIn("(inputs.os != 'macos-15' || inputs.scope == 'crates_only')", crates)
        self.assertEqual(self.platform["build-release"]["if"], "inputs.scope != 'crates_only'")
        for job in ("test-e2e", "test-stable"):
            self.assertIn("needs.build-release.outputs.archive == 'success'", self.platform[job]["if"])
        suites = " ".join(self.jobs["windows-jobs"]["strategy"]["matrix"]["suite"].split())
        self.assertIn("""'forge-tool' && '["test-tool","test-e2e","clippy"]'""", suites)
        self.assertIn("""'crates_only' && '["test-crates","clippy"]'""", suites)
        self.assertIn("""|| '["test-crates","test-tool","test-e2e","clippy"]'""", suites)

    def test_only_docs_can_skip_an_entire_platform(self):
        for name, dependency in (("test", "unix"), ("windows", "windows-jobs")):
            job = self.jobs[name]
            self.assertEqual(job["if"], "always()")
            self.assertEqual(job["needs"], ["changes", dependency])
            self.assertEqual(self.jobs[dependency]["if"], "needs.changes.outputs.scope != 'docs_only'")
            step = job["steps"][0]
            self.assertIn("needs.changes.outputs.scope == 'docs_only'", step["env"]["DOCS"])
            for change, docs, result, ok in [
                ("success", "false", "success", True), ("success", "true", "skipped", True),
                ("success", "false", "skipped", False), ("success", "true", "failure", False),
                ("failure", "true", "skipped", False), ("success", "false", "cancelled", False),
                ("success", "false", "failure", False), ("failure", "false", "success", False),
            ]:
                with self.subTest(job=name, change=change, docs=docs, result=result):
                    env = dict(os.environ, CHANGES=change, DOCS=docs, RESULT=result)
                    rc = subprocess.run(["bash", "-e", "-c", step["run"]], env=env).returncode
                    self.assertEqual(rc == 0, ok)


class ReleasePartsTests(unittest.TestCase):
    def setUp(self):
        root = HERE.parents[1] / ".github/workflows"
        workflow = yaml.safe_load((root / "_build-release.yml").read_text())
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        self.jobs = workflow["jobs"]
        for job in self.jobs.values():
            self.assertIs(job["strategy"]["fail-fast"], False)
            self.assertIs(job["steps"][0]["with"]["persist-credentials"], False)
        build, package = self.jobs["build"], self.jobs["package"]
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

    def test_only_linux_builds_and_packages_use_pinned_containers(self):
        hosts = {host["target"]: host for host in self.hosts}
        for arch, runner in [("x86_64", "ubuntu-24.04"), ("aarch64", "ubuntu-24.04-arm")]:
            host = hosts.pop(f"{arch}-unknown-linux-gnu")
            self.assertEqual(host["os"], runner)
            self.assertRegex(host["container"], rf"^quay\.io/pypa/manylinux_2_28_{arch}@sha256:[0-9a-f]{{64}}$")
        self.assertEqual(set(hosts), {"aarch64-apple-darwin", "x86_64-pc-windows-msvc"})
        for host in hosts.values():
            self.assertNotIn("container", host)
        for job in self.jobs.values():
            self.assertEqual(job["runs-on"], "${{ matrix.host.os }}")
            self.assertEqual(job["container"], "${{ matrix.host.container || '' }}")
            prepare = next(step for step in job["steps"] if step.get("name") == "Check glibc and prepare the Linux container")
            self.assertEqual(prepare["if"], "runner.os == 'Linux'")
            self.assertIn("getconf GNU_LIBC_VERSION", prepare["run"])
            self.assertIn("glibc 2.28", prepare["run"])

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


class LinuxReleaseTests(unittest.TestCase):
    cli = "smoke/bin/forge"
    plugins = [f"smoke/backend/{folder}librustc_codegen_forge.so"
               for folder in ("", "1.100.1/", "1.99.1/", "nightly-test/")]

    def setUp(self):
        workflow = yaml.safe_load((HERE.parents[1] / ".github/workflows/_build-release.yml").read_text())
        steps = workflow["jobs"]["package"]["steps"]
        names = [step.get("name") for step in steps]
        index = names.index("Check Linux glibc versions and dependencies")
        self.assertLess(names.index("Extract the release archive"), index)
        self.assertLess(index, names.index("Smoke test the packaged binary and bundled plugins"))
        self.assertEqual(steps[index]["if"], "runner.os == 'Linux'")
        self.assertEqual(steps[index]["shell"], "python3 {0}")
        self.audit = steps[index]

    def check_archive(self, changed=None, *, versions=None, dynamic=None):
        # Execute the workflow's Python step with per-file readelf output.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            readelf = root / "readelf"
            readelf.write_text('#!/bin/sh\nset -eu\ntest "$2" = --wide\ncat "$3.$1"\n')
            readelf.chmod(0o755)
            for path in [self.cli, *self.plugins]:
                elf = root / path
                elf.parent.mkdir(parents=True, exist_ok=True)
                elf.touch()
                info = ("  002: 2 (GLIBC_2.2.5) 3 (GLIBC_2.9)\n"
                        "  0x0010: Name: GLIBC_2.28  Flags: none  Version: 4\n")
                deps = " 0x0001 (NEEDED)  Shared library: [libc.so.6]\n"
                if path in self.plugins:
                    deps += " 0x0001 (NEEDED)  Shared library: [librustc_driver-0123456789abcdef.so]\n"
                Path(f"{elf}.-V").write_text(versions if path == changed and versions is not None else info)
                Path(f"{elf}.-d").write_text(dynamic if path == changed and dynamic is not None else deps)
            env = dict(os.environ, **self.audit["env"], FORGE_TOOLCHAIN="nightly-test",
                       PATH=f"{temp}:{os.environ['PATH']}")
            return subprocess.run([sys.executable, "-c", self.audit["run"]], cwd=root,
                                  env=env, text=True, capture_output=True)

    def test_accepts_glibc_2_28_and_plugin_drivers(self):
        result = self.check_archive()
        self.assertEqual(result.returncode, 0, result.stderr)
        for path in [self.cli, *self.plugins]:
            self.assertIn(path, result.stdout)

    def test_rejects_newer_weak_and_non_numeric_versions_on_every_file(self):
        for path, version in zip([self.cli, *self.plugins], [
            "GLIBC_2.29", "GLIBC_ABI_DT_RELR", "GLIBC_PRIVATE", "GLIBC_2.28.1", "GLIBC_2.100",
        ]):
            with self.subTest(path=path, version=version):
                info = f"2 (GLIBC_2.28)\n  Name: {version}  Flags: WEAK  Version: 5\n"
                result = self.check_archive(path, versions=info)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(path, result.stderr)
                self.assertIn(version, result.stderr)

    def test_rejects_unexpected_dependencies_on_every_file(self):
        for path, library in zip([self.cli, *self.plugins], [
            "librustc_driver-0123456789abcdef.so", "librustc_driver-1234.so.extra",
            "libssl.so.3", "libstdc++.so.6", "/opt/libc.so.6",
        ]):
            with self.subTest(path=path, library=library):
                deps = f"(NEEDED) Shared library: [libc.so.6]\n(NEEDED) Shared library: [{library}]\n"
                result = self.check_archive(path, dynamic=deps)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(path, result.stderr)
                self.assertIn(library, result.stderr)

    def test_rejects_missing_or_malformed_metadata(self):
        for fields in [dict(versions=""), dict(dynamic=""),
                       dict(dynamic="(NEEDED) Shared library: [libc.so.6]\n(NEEDED) <corrupt>")]:
            with self.subTest(fields=fields):
                self.assertNotEqual(self.check_archive(self.cli, **fields).returncode, 0)


class RustcSuiteTests(unittest.TestCase):
    def test_dispatch_matrix(self):
        for suite in ("core", "alloc", "std", "ui", "all"):
            for mode in ("default", "static", "both"):
                with self.subTest(suite=suite, mode=mode):
                    jobs = rustc_tests.plan(suite, mode)
                    want = [] if suite == "ui" else ["stdlib" if suite == "all" else suite]
                    if suite in ("all", "ui"):
                        want += ["ui-default", "ui-static"] if mode == "both" else ["ui-" + mode]
                    self.assertEqual([job["name"] for job in jobs], want)

    def test_ui_failures_are_advisory_but_missing_results_are_not(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            job = rustc_tests.plan("ui", "default")
            report = dict(header=["# Results"], rows=["default row"], details=[],
                          counts={"ui-default": 1}, failures={"ui-default": ["a<b"]})
            (root / "ui-default.status").write_text("success 55")
            result = root / "ui-default.json"
            result.write_text(json.dumps(report))
            text, failed = rustc_tests.summary(job, root, "success", "success")
            self.assertFalse(failed)
            self.assertIn("a&lt;b", text)
            self.assertIn("55 s", text)
            self.assertIn("--suite ui --ui-mode default", text)
            result.write_text(json.dumps(dict(report, counts={})))
            jobs = rustc_tests.plan("all", "both")
            text, failed = rustc_tests.summary(jobs, root, "success", "success")
            self.assertTrue(failed)
            self.assertIn("ui-default: incomplete", text)
            self.assertIn("ui-static: missing", text)
            self.assertIn("stdlib: missing", text)
            self.assertIn("default row", text)

    def test_stdlib_waits_for_all_suites_after_a_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "lib/rustlib/src/rust/library/std/Cargo.toml"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('crate-type = ["dylib", "rlib"]')
            (root / "plugin").touch()
            rustc = root / "rustc"
            rustc.write_text("""#!/bin/sh
case "$2" in
    -vV) printf 'host: test-host\\ncommit-hash: abc\\nrelease: test\\n' ;;
    --print) echo "$FIXTURE" ;;
    *) exit 1 ;;
esac
""")
            rustc.chmod(0o755)
            cargo = root / "cargo"
            cargo.write_text("""#!/bin/sh
case " $* " in
    *" -p sysroot "*)
        echo build >> "$FIXTURE/builds"
        mkdir -p "$FIXTURE/work/target-stdlib/test-host/release"
        touch "$FIXTURE/work/target-stdlib/test-host/release/libcore.rlib" ;;
    *" -p coretests "*)
        echo "test core_test ... FAILED"
        echo "test result: FAILED. 0 passed; 1 failed; 0 ignored;"
        exit 1 ;;
    *" -p std "*)
        python3 -c 'import signal; assert signal.getsignal(signal.SIGINT) != signal.SIG_IGN' || exit 1
        echo "test result: ok. 2 passed; 0 failed; 0 ignored;" ;;
    *) echo "test result: ok. 2 passed; 0 failed; 0 ignored;" ;;
esac
""")
            cargo.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", FIXTURE=temp)
            result = subprocess.run([HERE.parents[1] / "tests/run_rustc_suite.sh", "--suite", "stdlib",
                                     "--plugin", "plugin", "--workdir", "work", "--allow-ui-failures",
                                     "--summary-json", "report.json", "--summary-md", "report.md"],
                                    env=env, cwd=root, text=True, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["counts"], dict(core=1, alloc=2, std=2))
            self.assertEqual(report["failures"], {"core": ["core_test"]})
            self.assertEqual((root / "builds").read_text(), "build\n")
            self.assertIn("liballoc", (root / "report.md").read_text())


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
            env = dict(os.environ, **settings, CI_FORGE_HOME=temp, FORGE_BLOOD_BIN="/ambient",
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

    def test_nextest_keeps_the_build_toolchain_outside_the_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkout = root / "checkout"
            checkout.mkdir()
            tools = root / "bin"
            tools.mkdir()
            for name, script in {
                "forge": "exit 1",
                "rustup": 'test "$*" = "show active-toolchain" && echo "nightly-test (directory override)"',
                "rustc": """if [ "$1" = -V ]; then
    echo "${RUSTUP_TOOLCHAIN:-stable}"
else
    unset RUSTUP_TOOLCHAIN
    PATH=$HOST_PATH exec rustc "$@"
fi""",
                "cargo-nextest": """cd "$RUNNER_TEMP"
export NEXTEST=1 RUSTC=build-rustc
exec "$(printenv "$CI_FORGE_RUNNER_VAR")" sh -c 'exec "${RUSTC:-rustc}" -V'
""",
            }.items():
                tool = tools / name
                tool.write_text("#!/bin/sh\nset -eu\n" + script + "\n")
                tool.chmod(0o755)
            env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", HOST_PATH=os.environ["PATH"],
                       RUNNER_TEMP=temp, CI_FORGE_HOME=temp, CI_FORGE_STORE=str(root / "store"))
            env.pop("RUSTUP_TOOLCHAIN", None)
            for args, settings, expected in [
                ([], {}, "nightly-test"),
                ([], {"RUSTUP_TOOLCHAIN": "inherited"}, "inherited"),
                (["+explicit"], {"RUSTUP_TOOLCHAIN": "inherited"}, "explicit"),
            ]:
                with self.subTest(expected=expected):
                    result = subprocess.run([HERE / "forge.sh", *args, "nextest", "run"], cwd=checkout,
                                            env=dict(env, **settings), text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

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

    def test_wasm_xargs_records_have_no_empty_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            compiler = root / "rustc"
            compiler.write_text('#!/bin/sh\necho "$@" >> "$TMPDIR/calls"\nexit 1\n')
            compiler.chmod(0o755)
            env = dict(os.environ, RUSTC_BIN=str(compiler), JOBS="1", TMPDIR=temp,
                       OUT=str(root / "out"), OPTS="3", PROGRAMS="arith.rs")
            result = subprocess.run([HERE.parents[1] / "tests/run_wasm.sh"], env=env, capture_output=True)
            self.assertEqual(result.returncode, 1)
            fields = (root / "out/tasks").read_bytes().split(b"\0")
            self.assertEqual(fields.pop(), b"")
            self.assertNotIn(b"", fields)
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(len(fields), 4 * len(calls))
            self.assertNotIn("-Ctarget-feature", calls[0])
            for feature in ("+simd128", "-simd128"):
                self.assertTrue(any(f"-Ctarget-feature={feature}" in call for call in calls))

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

    def test_intentional_skips_need_no_report(self):
        jobs = [dict(name="test-crates", conclusion="skipped", started_at=None, completed_at=None)]
        self.assertIn("0 reported failures, 0 unsuccessful jobs", render(self.root, jobs))
        jobs.append(dict(name="clippy", conclusion="failure", started_at=None, completed_at=None))
        self.assertIn("0 reported failures, 1 unsuccessful jobs", render(self.root, jobs))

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
