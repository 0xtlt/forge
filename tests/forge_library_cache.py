"""Compare a reused local library with a clean build at the same checkout."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check(forge, triple, root):
    target = root / "target"
    store = root / "store"
    lib = "liblocal-*.forge-lto"
    env = dict(os.environ, CARGO_HOME=str(root / "cargo"), FORGE_HOME=str(root / "home"),
               CARGO_TARGET_DIR=str(target), FORGE_TIME="1",
               # The unit itself would hit in the second checkout.
               FORGE_RELOCATE_WORKSPACE="0")
    if os.name == "nt":
        env["RUSTFLAGS"] = "-Clink-arg=-Wl,--no-insert-timestamp"

    def build(project, cache, hits):
        if target.exists():
            shutil.rmtree(target)
        result = subprocess.run(
            [forge, "build", "--release", "--offline", "--target", triple, "-vv"],
            cwd=project, env=dict(env, FORGE_STORE=str(cache)), capture_output=True,
        )
        log = result.stderr.decode(errors="replace")
        if result.returncode or log.count("reused optimized library IR") != hits:
            raise AssertionError(log)
        sidecar, = (p for p in target.rglob(lib) if ".forge-ids" not in p.parts)
        return tuple(hashlib.sha256(sidecar.with_suffix(ext).read_bytes()).digest()
                     for ext in [".forge-lto", ".rlib", ".rmeta"])

    first = root / "first"
    (first / "src").mkdir(parents=True)
    (first / "Cargo.toml").write_text('[package]\nname="local"\nversion="0.1.0"\nedition="2021"\n[workspace]\n')
    src = Path("src/lib.rs")
    code = '#[no_mangle] #[inline(never)] pub extern "C" fn answer(x: u32) -> u32 { x + 1 }'
    (first / src).write_text(code)
    second = root / "second-checkout"
    shutil.copytree(first, second)
    build(first, store, 0)
    reused = build(second, store, 1)
    # A whole-unit hit would bypass the backend. An independent store
    # forces rustc to regenerate every output at exactly the same path.
    assert reused == build(second, root / "reference", 0)
    (second / src).write_text(code.replace("x + 1", "x + 2"))
    edited = build(second, store, 0)
    assert edited[0] != reused[0]
    assert edited == build(second, root / "reference-edited", 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="forge-library-") as directory:
        check(Path(sys.argv[1]).resolve(), sys.argv[2], Path(directory).resolve())
