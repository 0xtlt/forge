"""Check that a Cargo target preflight does not retry a failed sparse index."""

import http.server
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


def main(forge, target):
    requests = []

    class UnavailableIndex(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_error(503)

        def log_message(self, *args):
            pass

    with tempfile.TemporaryDirectory() as directory, http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), UnavailableIndex
    ) as server:
        url = f"sparse+http://127.0.0.1:{server.server_port}/index/"
        root = Path(directory)
        project = root / "project"
        (project / "src").mkdir(parents=True)
        (project / ".cargo").mkdir()
        (project / ".cargo/config.toml").write_text(f'[registries.fixture]\nindex = "{url}"\n')
        (project / "Cargo.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n'
            '[dependencies]\ndep = { version = "=1.0.0", registry = "fixture" }\n'
            '[profile.release]\npanic = "abort"\n[workspace]\n'
        )
        (project / "src/lib.rs").write_text("pub fn app() {}\n")
        (project / "examples").mkdir()
        (project / "examples/demo.rs").write_text("fn main() {}\n")
        checksum = "0" * 64
        lock = (
            'version = 4\n[[package]]\nname = "app"\nversion = "0.1.0"\ndependencies = ["dep"]\n'
            f'[[package]]\nname = "dep"\nversion = "1.0.0"\nsource = "{url}"\n'
            f'checksum = "{checksum}"\n'
        )
        lockfile = project / "Cargo.lock"
        lockfile.write_bytes(lock.encode())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for selection in ("--lib", "--tests", "--example=demo", "--examples", "--all-targets"):
                requests.clear()
                env = dict(os.environ, CARGO_HOME=str(root / selection), CARGO_NET_OFFLINE="false", CARGO_HTTP_PROXY="",
                           FORGE_HOME=str(root / "forge"), FORGE_STORE=str(root / "store"),
                           CARGO_TARGET_DIR=str(root / "target"))
                result = subprocess.run(
                    [forge, "build", "--release", "--locked", selection, "--target", target,
                     "--config", "net.retry=0"],
                    cwd=project, env=env, capture_output=True,
                )
                if result.returncode == 0 or requests != ["/index/config.json"] or lockfile.read_bytes() != lock.encode():
                    raise SystemExit(f"{selection} returned {result.returncode}, GETs {requests}\n"
                                     + result.stderr.decode(errors="replace"))
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
