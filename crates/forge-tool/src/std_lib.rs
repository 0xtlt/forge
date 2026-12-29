//! Opt-in libraries. Ship source, never compiler-specific .rlib or proc-macro
//! binaries. The ordinary store takes care of reuse and invalidation.
use crate::{child, front, private_tmp::PrivateDir};
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

const HELP: &str = "\
usage: forge std add [json|yaml|toml]...
       forge std warm [--release] [json|yaml|toml]...

Omit modules to enable all three formats. Adding another module preserves
the existing selection and never replaces an installed source file.

add   Write forge-libs/ beside Cargo.toml and add forge-std by relative path.
      Commit the directory, Cargo.toml and Cargo.lock for other Cargo users.
warm  Build the bundled Rust libraries in a temporary project for the local
      store. No project files are changed. Match the profile of future builds.";

const DIR: &str = "forge-libs";
const DEP: &str = "forge-libs/forge-std";

macro_rules! sources {
    ($($file:literal),+ $(,)?) => {
        &[$(($file, include_str!(concat!("../../", $file)))),+]
    };
}

const FILES: &[(&str, &str)] = sources![
    "forge-rt/Cargo.toml",
    "forge-rt/README.md",
    "forge-rt/src/lib.rs",
    "forge-serde/Cargo.toml",
    "forge-serde/README.md",
    "forge-serde/src/impls.rs",
    "forge-serde/src/lib.rs",
    "forge-serde/src/select.rs",
    "forge-serde/src/value.rs",
    "forge-serde-derive/Cargo.toml",
    "forge-serde-derive/README.md",
    "forge-serde-derive/src/attr.rs",
    "forge-serde-derive/src/emit.rs",
    "forge-serde-derive/src/enums.rs",
    "forge-serde-derive/src/lib.rs",
    "forge-serde-derive/src/model.rs",
    "forge-json/Cargo.toml",
    "forge-json/README.md",
    "forge-json/src/codec.rs",
    "forge-json/src/decode.rs",
    "forge-json/src/encode.rs",
    "forge-json/src/lib.rs",
    "forge-json/src/raw.rs",
    "forge-json/src/reader.rs",
    "forge-json/src/scan.rs",
    "forge-json/src/stream.rs",
    "forge-yaml/Cargo.toml",
    "forge-yaml/README.md",
    "forge-yaml/src/block.rs",
    "forge-yaml/src/encode.rs",
    "forge-yaml/src/flow.rs",
    "forge-yaml/src/lib.rs",
    "forge-yaml/src/scalar.rs",
    "forge-yaml/src/stream.rs",
    "forge-yaml/src/tag.rs",
    "forge-toml/Cargo.toml",
    "forge-toml/README.md",
    "forge-toml/src/decode.rs",
    "forge-toml/src/encode.rs",
    "forge-toml/src/lib.rs",
    "forge-toml/src/scalar.rs",
    "forge-toml/src/table.rs",
    "forge-std/Cargo.toml",
    "forge-std/README.md",
    "forge-std/src/lib.rs",
];

fn bundled() -> impl Iterator<Item = (&'static str, &'static str)> {
    FILES.iter().copied().chain([
        ("LICENSE-MIT", include_str!("../../../LICENSE-MIT")),
        ("LICENSE-APACHE", include_str!("../../../LICENSE-APACHE")),
    ])
}

fn write_sources(root: &Path) -> io::Result<()> {
    for (name, contents) in bundled() {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, contents)?;
    }
    Ok(())
}

fn add(toolchain: Option<&str>, modules: &[&str]) -> Result<i32, String> {
    let dir = std::env::current_dir().map_err(|e| e.to_string())?;
    let manifest = fs::read_to_string("Cargo.toml").map_err(|e| format!("Cargo.toml: {e}"))?;
    let doc = toml_edit::Document::parse(&manifest).map_err(|e| e.to_string())?;
    if doc.get("package").is_none() {
        return Err("run this command in the package that needs forge-std".into());
    }
    let dest = dir.join(DIR);
    if let Some(dep) = doc.get("dependencies").and_then(|d| d.get("forge-std")) {
        if dep.get("path").and_then(|p| p.as_str()) != Some(DEP)
            || !dest.join("forge-std/Cargo.toml").is_file()
        {
            return Err("forge-std is already declared, leaving the manifest unchanged".into());
        }
        let defaults = dep
            .get("default-features")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let features = dep.get("features").and_then(|v| v.as_array());
        if defaults
            || (!modules.is_empty()
                && modules
                    .iter()
                    .all(|m| features.is_some_and(|fs| fs.iter().any(|v| v.as_str() == Some(*m)))))
        {
            eprintln!(
                "forge std: requested modules are already enabled, keeping the local sources"
            );
            return Ok(0);
        }
    } else {
        if dest.symlink_metadata().is_ok() {
            return Err(format!("{DIR} already exists, refusing to replace it"));
        }
        let tmp = PrivateDir::new_in(&dir, "std").map_err(|e| e.to_string())?;
        write_sources(tmp.path()).map_err(|e| e.to_string())?;
        fs::rename(tmp.path(), &dest).map_err(|e| format!("{DIR}: {e}"))?;
        tmp.keep();
    }
    // Cargo owns all manifest, workspace and lockfile editing. As with other
    // path dependencies the project stays buildable without this CLI.
    let mut args = Vec::new();
    if let Some(tc) = toolchain {
        args.push(tc.to_string());
    }
    args.extend(["add", "--offline", "--path", DEP].map(str::to_owned));
    if modules.is_empty() {
        args.push("--default-features".into());
    } else {
        args.extend([
            "--no-default-features".into(),
            "--features".into(),
            modules.join(","),
        ]);
    }
    let code = front::cargo(&args);
    if code != 0 {
        eprintln!("forge std: bundled sources are in {DIR}. Retry with `cargo add --path {DEP}`.");
    }
    Ok(code)
}

fn warm(toolchain: Option<&str>, release: bool, modules: &[&str]) -> Result<i32, String> {
    let tmp = PrivateDir::new("std-warm").map_err(|e| e.to_string())?;
    let dir = tmp.path();
    write_sources(&dir.join(DIR)).map_err(|e| e.to_string())?;
    let features = if modules.is_empty() {
        String::new()
    } else {
        format!(", default-features = false, features = {modules:?}")
    };
    let manifest = format!(
        "[package]\nname = \"forge-std-warm\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\
        [workspace]\n[dependencies]\nforge-std = {{ path = \"{DEP}\"{features} }}\n"
    );
    fs::write(dir.join("Cargo.toml"), manifest).map_err(|e| e.to_string())?;
    fs::create_dir(dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        dir.join("src/main.rs"),
        "fn main() { let _ = forge_std::CompactStr::default(); }\n",
    )
    .map_err(|e| e.to_string())?;
    let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    if let Some(raw) = toolchain {
        cmd.arg(raw);
    } else if let Some(tc) = front::find_toolchain(None)?.name() {
        cmd.arg(format!("+{tc}"));
    }
    cmd.current_dir(dir)
        .args(["build", "--offline", "--target-dir", "target"]);
    if release {
        cmd.arg("--release");
    }
    let status = child::status(&mut cmd).map_err(|e| e.to_string())?;
    Ok(status.code().unwrap_or(1))
}

pub fn run(toolchain: Option<&str>, args: &[String]) -> i32 {
    let Some((verb, options)) = args.split_first() else {
        eprintln!("{HELP}");
        return 2;
    };
    if matches!(verb.as_str(), "help" | "--help" | "-h") {
        println!("{HELP}");
        return 0;
    }
    let mut modules = Vec::new();
    let mut release = false;
    for option in options {
        match option.as_str() {
            "--release" if verb == "warm" && !release => release = true,
            name @ ("json" | "yaml" | "toml") => {
                if !modules.contains(&name) {
                    modules.push(name);
                }
            }
            _ => {
                eprintln!("{HELP}");
                return 2;
            }
        }
    }
    let result = match verb.as_str() {
        "add" => add(toolchain, &modules),
        "warm" => warm(toolchain, release, &modules),
        _ => {
            eprintln!("{HELP}");
            return 2;
        }
    };
    result.unwrap_or_else(|e| {
        eprintln!("forge std: {e}");
        1
    })
}
