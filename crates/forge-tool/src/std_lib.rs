//! Opt-in libraries. Ship source, never compiler-specific .rlib or proc-macro
//! binaries. The ordinary store takes care of reuse and invalidation.
mod upgrade;

use crate::{child, front, private_tmp::PrivateDir};
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

const HELP: &str = "\
usage: forge std add [json|yaml|toml|alloc|alloc-hardened|hash|time|log|regex|full]...
       forge std warm [--release] [json|yaml|toml|alloc|alloc-hardened|hash|time|log|regex|full]...

Omit modules for JSON, YAML and TOML. Use full for all eight modules.
Use alloc-hardened for extra checks. Set #[global_allocator] in the app.
Adding modules preserves earlier choices. Older bundles are upgraded only
when the original forge-std manifest and library are intact.

add   Write forge-libs/ beside Cargo.toml and add forge-std by relative path.
      Commit the directory, Cargo.toml and Cargo.lock for other Cargo users.
warm  Build the bundled Rust libraries in a temporary project for the local
      store. No project files are changed. Match the profile of future builds.";

const DIR: &str = "forge-libs";
const DEP: &str = "forge-libs/forge-std";

macro_rules! sources {
    ($($name:literal => [$($file:literal),+ $(,)?]),+ $(,)?) => {
        &[$(
            (concat!($name, "/Cargo.toml"), include_str!(concat!(env!("OUT_DIR"), "/", $name, ".toml"))),
            (concat!($name, "/README.md"), bundled_str!("crates/", $name, "/README.md")),
            $((concat!($name, "/src/", $file), bundled_str!("crates/", $name, "/src/", $file)),)+
        )+
        ("LICENSE-MIT", bundled_str!("LICENSE-MIT")),
        ("LICENSE-APACHE", bundled_str!("LICENSE-APACHE"))]
    };
}

const FILES: &[(&str, &str)] = sources![
    "forge-rt" => ["lib.rs"],
    "forge-serde" => ["impls.rs", "lib.rs", "select.rs", "value.rs"],
    "forge-serde-derive" => ["attr.rs", "emit.rs", "enums.rs", "lib.rs", "model.rs"],
    "forge-json" => ["codec.rs", "decode.rs", "encode.rs", "lib.rs", "raw.rs", "reader.rs", "scan.rs", "stream.rs"],
    "forge-yaml" => ["block.rs", "encode.rs", "flow.rs", "lib.rs", "scalar.rs", "stream.rs", "tag.rs"],
    "forge-toml" => ["decode.rs", "encode.rs", "lib.rs", "scalar.rs", "table.rs"],
    "forge-allocator-core" => [
        "arena.rs", "audit.rs", "classes.rs", "cold.rs", "depot.rs", "domain.rs",
        "heap.rs", "large.rs", "large/cache.rs", "lib.rs", "os.rs", "page.rs",
        "quarantine.rs", "radix.rs", "segment.rs", "sync.rs",
    ],
    "forge-allocator-os" => ["lib.rs", "tls.rs", "unix.rs", "windows.rs"],
    "forge-allocator-abi" => ["lib.rs", "sdk.rs", "shims.rs"],
    "forge-hash" => [
        "lib.rs", "digest.rs", "fast.rs", "sha256.rs", "blake3/mod.rs", "blake3/compress.rs",
        "blake3/compress/avx2.rs", "blake3/compress/x86.rs", "blake3/compress/neon.rs",
    ],
    "forge-time" => ["civil.rs", "lib.rs", "rfc3339.rs"],
    "forge-log" => ["filter.rs", "format.rs", "lib.rs", "macros.rs", "value.rs"],
    "forge-regex" => ["class.rs", "dfa.rs", "iter.rs", "lib.rs", "linear.rs", "literal.rs", "pike.rs", "program.rs", "replace.rs", "set.rs", "simd.rs", "syntax.rs", "unicode.rs"],
    "forge-std" => ["lib.rs"],
];

fn write_sources(root: &Path) -> io::Result<()> {
    // Cargo resolves optional path dependencies even when disabled. Ship
    // their library sources together so later additions need no rewrites.
    for &(name, contents) in FILES {
        // The ABI manifest ends with the unbundled benchmark target.
        let contents = if name == "forge-allocator-abi/Cargo.toml" {
            contents
                .split_once("[[bench]]")
                .map_or(contents, |(lib, _)| lib)
        } else {
            contents
        };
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
    let mut defaults = modules.is_empty();
    if let Some(dep) = doc.get("dependencies").and_then(|d| d.get("forge-std")) {
        if dep.get("path").and_then(|p| p.as_str()) != Some(DEP) {
            return Err("forge-std is already declared, leaving the manifest unchanged".into());
        }
        let upgraded = upgrade::ensure(&dest)?;
        let has_defaults = dep
            .get("default-features")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let features = dep.get("features").and_then(|v| v.as_array());
        let has =
            |name: &str| features.is_some_and(|fs| fs.iter().any(|v| v.as_str() == Some(name)));
        let enabled = if modules.is_empty() {
            has_defaults || has("full")
        } else {
            modules.iter().all(|&name| {
                has(name)
                    || (has("full") && name != "alloc-hardened")
                    || (has_defaults && matches!(name, "json" | "yaml" | "toml"))
                    || (name == "alloc" && has("alloc-hardened"))
            })
        };
        if enabled && !upgraded {
            eprintln!(
                "forge std: requested modules are already enabled, keeping the local sources"
            );
            return Ok(0);
        }
        defaults |= has_defaults;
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
    args.push(if defaults {
        "--default-features".into()
    } else {
        "--no-default-features".into()
    });
    if !modules.is_empty() {
        args.extend(["--features".into(), modules.join(",")]);
    }
    let code = front::cargo(&args);
    if code != 0 {
        eprintln!(
            "forge std: bundled sources are in {DIR}. Retry with `cargo {}`.",
            args.join(" ")
        );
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
            name @ ("json" | "yaml" | "toml" | "alloc" | "alloc-hardened" | "hash" | "time"
            | "log" | "regex" | "full") => {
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
