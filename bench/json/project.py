"""Generate minimal independent clients. No benchmark dependencies enter Forge."""
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BACKENDS = ("serde", "simd", "json", "std")
STORAGE = ("compact", "owned", "borrow")


def project(dest, repo, backend, storage, main, vendor=False):
    assert backend in BACKENDS and storage in STORAGE
    dest.mkdir(exist_ok=True, parents=True)
    src = dest / "src"
    src.mkdir(exist_ok=True)
    shutil.copyfile(HERE / main, src / "main.rs")
    shutil.copyfile(HERE / "model.rs", src / "model.rs")
    if backend == "serde":
        deps = 'serde = { version = "=1.0.230", features = ["derive"] }\nserde_json = "=1.0.157"'
    elif backend == "simd":
        deps = 'serde = { version = "=1.0.230", features = ["derive"] }\nsimd-json = "=0.19.0"'
    elif not vendor:
        deps = f'forge-{backend} = {{ path = "{repo}/crates/forge-{backend}" }}'
    else:
        deps = ""
    features = "\n".join(f"{key} = []" for key in (*BACKENDS, *STORAGE, "count"))
    (dest / "Cargo.toml").write_text(f'''[package]
name = "events"
version = "0.1.0"
edition = "2021"

[features]
default = ["{backend}", "{storage}"]
{features}

[dependencies]
{deps}

[workspace]
''')
