"""Optional Linux HTTP measurements for the pinned Chirper application."""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# MySQL 8.4.13, multi-platform manifest.
MYSQL = "docker.io/library/mysql@sha256:32e5836cf9530d670b55a27114f647c7d6bca27efacb87b47f83b41e7362c378"
LABELS = ("cargo", "baseline", "head")
FEED = "/api/v1/chirps"
PAGES = (FEED, FEED + "?page=2", FEED + "?page=1")
EVENT = "L1-icache-load-misses"


def cpu_groups() -> list[list[int]]:
    """Keep SMT siblings together so the client never shares an app core."""
    groups: dict[str, list[int]] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        groups.setdefault(topology.read_text().strip(), []).append(cpu)
    return list(groups.values())


def cpus(ids: list[int]) -> str:
    return ",".join(map(str, ids))


@contextmanager
def mysql(engine: str, db_cpus: str):
    password = secrets.token_hex(16)
    name = "forge-chirper-" + secrets.token_hex(8)
    env = dict(os.environ, MYSQL_PASSWORD=password)
    try:
        subprocess.run(
            [engine, "run", "--rm", "-d", "--name", name, "--cpuset-cpus", db_cpus,
             "--tmpfs", "/var/lib/mysql", "-p", "127.0.0.1::3306",
             "-e", "MYSQL_RANDOM_ROOT_PASSWORD=yes", "-e", "MYSQL_DATABASE=chirper",
             "-e", "MYSQL_USER=chirper", "-e", "MYSQL_PASSWORD", MYSQL],
            check=True, env=env, stdout=subprocess.DEVNULL, timeout=300,
        )
        addr = subprocess.check_output([engine, "port", name, "3306/tcp"], text=True, timeout=10).strip()
        for _ in range(90):
            ready = subprocess.run(
                [engine, "exec", name, "mysqladmin", "-h127.0.0.1", "ping", "--silent"],
                capture_output=True, timeout=10, check=False,
            )
            if ready.returncode == 0:
                yield f"mysql://chirper:{password}@{addr}/chirper"
                return
            time.sleep(1)
        raise RuntimeError("MySQL did not become ready")
    finally:
        rm = subprocess.run([engine, "rm", "-fv", name], capture_output=True, text=True, timeout=30, check=False)
        if rm.returncode and not any(s in rm.stderr.lower() for s in ("no such container", "no container with name")):
            raise RuntimeError(f"could not remove {name}: {rm.stderr.strip()}")


@contextmanager
def server(binary: Path, cwd: Path, env: dict[str, str], port: int, cores: list[int]):
    cmd = ["taskset", "-c", cpus(cores), str(binary), "serve", "--host", "127.0.0.1", "--port", str(port)]
    with subprocess.Popen(cmd, cwd=cwd, env=dict(env, TOKIO_WORKER_THREADS=str(len(cores))),
                          stdout=subprocess.DEVNULL) as proc:
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(f"{binary.name} exited during startup ({proc.returncode})")
                try:
                    with urllib.request.urlopen(env["APP_URL"] + "/up", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Chirper did not become ready")
            yield proc.pid
        finally:
            proc.kill()


def fixture(url: str) -> dict[str, Any]:
    """Compare parsed JSON for every page and detail used by the load generator."""
    result = {}
    for path in (*PAGES, *(f"{FEED}/{i}" for i in range(101, 201))):
        with urllib.request.urlopen(url + path, timeout=5) as response:
            result[path] = json.load(response)
    if any(not isinstance(result[path], dict) or len(result[path].get("data", [])) != 50 for path in PAGES):
        raise ValueError("expected 50 chirps per feed page")
    return result


def measure(url: str, pid: int, client: int, connections: int, perf: bool) -> dict[str, float]:
    lua = Path(__file__).with_suffix(".lua")
    wrk = ["taskset", "-c", str(client), "wrk", "-t1", f"-c{connections}", "-s", str(lua)]
    subprocess.run([*wrk, "-d2s", url], check=True, stdout=subprocess.DEVNULL, timeout=15)
    counters = ["perf", "stat", "-x,", "-e", EVENT + ":u", "-p", str(pid), "--"] if perf else []
    run = subprocess.run([*counters, *wrk, "-d8s", url], capture_output=True, text=True, timeout=30, check=True)
    stats = json.loads(run.stdout.strip().rpartition("\n")[2])
    if not stats.get("requests") or stats.get("errors") != 0:
        raise RuntimeError(f"invalid wrk sample: {stats}")
    status = Path(f"/proc/{pid}/status").read_text()
    peak = re.search(r"VmHWM:\s+(\d+)", status)
    if not peak:
        raise RuntimeError("no peak RSS for the Chirper process")
    stats["peak_rss_bytes"] = int(peak[1]) * 1024
    misses = re.search(rf"^(\d+),,{EVENT}", run.stderr, re.MULTILINE)
    if misses:
        stats["l1i_misses_per_request"] = int(misses[1]) / stats["requests"]
    return stats


def available(tool: str, *args: str) -> bool:
    if not shutil.which(tool):
        return False
    try:
        return subprocess.run([tool, *args], capture_output=True, timeout=15, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def benchmark(bins: dict[str, Path], work: Path, runs: int) -> dict[str, Any]:
    if sys.platform != "linux" or not all(shutil.which(x) for x in ("taskset", "wrk")):
        return {"status": "skipped", "reason": "requires Linux, taskset and wrk"}
    engine = next((e for e in ("podman", "docker") if available(e, "info")), None)
    if not engine:
        return {"status": "skipped", "reason": "requires Podman or Docker"}
    groups = cpu_groups()
    if len(groups) < 3:
        return {"status": "skipped", "reason": "requires separate app, database and client cores"}
    counts = [1, 4] if len(groups) >= 6 else [1]
    db = cpus([c for g in groups[max(counts):-1] for c in g])
    client = groups[-1][0]
    perf = available("perf", "stat", "-e", EVENT + ":u", "true")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    result = {"status": "ok", "engine": engine, "mysql": MYSQL, "db_cpus": db, "client_cpu": client, "profiles": []}
    reference = None
    if any(label not in bins for label in LABELS):
        raise RuntimeError("missing Chirper release binary")
    with mysql(engine, db) as database:
        env = {
            "PATH": os.environ["PATH"], "APP_ENV": "production", "APP_DEBUG": "false", "APP_URL": url,
            "APP_KEY": "base64:" + base64.b64encode(os.urandom(32)).decode(), "LOG_LEVEL": "warning",
            "DB_CONNECTION": "mysql", "DB_MAX_CONNECTIONS": "20", "DATABASE_URL": database,
        }
        subprocess.run([bins["cargo"], "migrate", "--force"], cwd=work / "proj-cargo", env=env,
                       check=True, timeout=90, stdout=subprocess.DEVNULL)
        for count in counts:
            cores = [g[0] for g in groups[:count]]
            samples = {label: [] for label in LABELS}
            for i in range(max(1, runs)):
                offset = i % len(LABELS)
                for label in LABELS[offset:] + LABELS[:offset]:
                    with server(bins[label], work / f"proj-{label}", env, port, cores) as pid:
                        if not samples[label]:
                            actual = fixture(url)
                            if reference is None:
                                reference = actual
                            if actual != reference:
                                raise ValueError(f"{label} JSON differs from cargo")
                        sample = measure(url, pid, client, 16 * count, perf)
                        samples[label].append(sample)
                        print(f"[laravel-rust] {count} CPU round {i + 1} {label}: {sample['req_s']:.1f} req/s", file=sys.stderr)
            medians = {
                label: {k: statistics.median(row[k] for row in rows) for k in rows[0] if all(k in r for r in rows)}
                for label, rows in samples.items()
            }
            result["profiles"].append({"cpus": cores, "connections": 16 * count, "samples": samples, "medians": medians})
    result["identical_json"] = True
    return result
