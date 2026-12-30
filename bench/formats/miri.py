#!/usr/bin/env python3
"""Exercise the upstream TOML and single-document YAML cases under isolated Miri."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def toml_cases(suite):
    tests = suite / "tests"
    for name in (tests / "files-toml-1.0.0").read_text().splitlines():
        if name.endswith(".toml"):
            yield name, tests / name, name.startswith("valid/")


def yaml_cases(suite):
    for source in sorted(suite.rglob("in.yaml")):
        name = str(source.parent.relative_to(suite))
        if source.with_name("error").exists():
            yield name, source, False
        elif source.with_name("in.json").exists():
            try:
                json.loads(source.with_name("in.json").read_text())
            except ValueError:
                continue
            yield name, source, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--toml-test", type=Path, required=True)
    parser.add_argument("--yaml-suite", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root / "src").mkdir()
        (root / "Cargo.toml").write_text(f'''[package]
name = "embedded-config-suites"
version = "0.1.0"
edition = "2021"
[workspace]
[dependencies]
forge-std = {{ path = "{args.repo.resolve()}/crates/forge-std", default-features = false, features = ["yaml", "toml"] }}
''')
        with (root / "src/main.rs").open("w") as code:
            code.write("use forge_std::{toml,yaml,Value};\nfn main() {\n")
            for fmt, cases, totals in [
                ("toml", toml_cases(args.toml_test.resolve()), (208, 509)),
                ("yaml", yaml_cases(args.yaml_suite.resolve()), (256, 94)),
            ]:
                code.write("let cases: &[(&str, &[u8], bool)] = &[\n")
                for name, file, valid in cases:
                    path = json.dumps(str(file), ensure_ascii=False)
                    code.write(f"({json.dumps(name)}, include_bytes!({path}), {json.dumps(valid)}),\n")
                code.write(f"""];
    let mut counts = (0,0);
    for &(id,input,expected) in cases {{
        let result = {fmt}::from_slice::<Value>(input);
        assert_eq!(result.is_ok(), expected, "{fmt} {{id}}: {{:?}}", result.err());
        if expected {{ counts.0 += 1; }} else {{ counts.1 += 1; }}
    }}
    assert_eq!(counts, {totals});
    println!("Miri {fmt} valid and invalid: {{counts:?}}");
""")
            code.write("}\n")
        env = dict(os.environ, MIRIFLAGS="-Zmiri-strict-provenance",
                   CARGO_TARGET_DIR=str(root / "target"), CARGO_PROFILE_DEV_OPT_LEVEL="0")
        subprocess.run(["cargo", "miri", "run", "--offline"], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
