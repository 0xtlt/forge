//! Opt-in standalone multi-language builds, after wrapper detection.
use crate::{allocator, store, wrapper};
use forge_iface::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

mod blood;
mod build;
mod cache;
mod go;
pub(crate) mod jobs;
mod leaf;
pub(crate) mod link;
mod manifest;
mod script;
#[cfg(unix)]
pub(crate) mod rust_lto;
use manifest::{Module, Plan, Project};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn host() -> Target {
    Target::new(wrapper::HOST_TARGET, usize::BITS as u8)
}

fn diff(args: &[String]) -> Result<i32> {
    let [cmd, a, b] = args else {
        return Err("usage: forge iface diff OLD NEW".into());
    };
    if cmd != "diff" {
        return Err("expected iface diff OLD NEW".into());
    }
    fn read(path: &str) -> Result<Interface> {
        let s = fs::read_to_string(path)?;
        if path.ends_with(".json") {
            Ok(Interface::from_json(&s)?)
        } else {
            Ok(Interface::resolve("diff", 1, "api", host(), parse(&s)?)?)
        }
    }
    let changes = read(a)?.diff(&read(b)?);
    if changes.is_empty() {
        println!("compatible: unchanged")
    }
    for change in &changes {
        println!("{change}")
    }
    Ok(i32::from(changes.iter().any(|c| c.starts_with("breaking"))))
}

const HELP: &str = "usage: forge hub build|check|run|test|clean [options] [-- program arguments]

Forge Hub builds standalone projects described by forge.toml in the current
directory. With a local [hub] table the same commands work without `hub`.
Blood packages build as standalone executables or mixed Hub modules.
JS, TS and PHP bin entries load generated native bindings on macOS and GNU/Linux.

  --forge-manifest PATH    select another Hub manifest
  --target NAME            select one target (alias: --bin)
  --all-targets            select every target
  --release                use the release profile
  --plan                   show the graph and interface hashes without compiling
  -j N, --jobs N           limit parallel jobs
  --explain-misses         report build and cache decisions
  --no-store               bypass the shared store
  --go-mode MODE           forge (default) or cache for Go packages
  --no-lto                 skip link-time optimization
  --require-inline A=B     require a direct call to be inlined in a release link
  --allocator POLICY       system (default), forge or forge-hardened

Use `forge iface diff OLD NEW` to compare interface contracts.";

pub fn dispatch(args: &[String]) -> Option<i32> {
    if let [cmd, rest @ ..] = args
        && cmd == "hub"
    {
        if rest.is_empty() || matches!(rest, [flag] if matches!(flag.as_str(), "-h" | "--help" | "help")) {
            println!("{HELP}");
            return Some(0);
        }
        return dispatch_command(rest, true);
    }
    dispatch_command(args, false)
}

fn dispatch_command(args: &[String], hub: bool) -> Option<i32> {
    // Accept the manifest selector on either side of the command.
    if args
        .first()
        .is_some_and(|s| s == "--forge-manifest" || s.starts_with("--forge-manifest="))
    {
        let at = if args[0] == "--forge-manifest" { 2 } else { 1 };
        if !args
            .get(at)
            .is_some_and(|s| matches!(s.as_str(), "build" | "check" | "run" | "test" | "clean"))
        {
            eprintln!("forge hub: expected --forge-manifest PATH COMMAND");
            return Some(1);
        }
        let mut reordered = args.to_vec();
        reordered[..=at].rotate_right(1);
        return dispatch_command(&reordered, hub);
    }
    let (cmd, args) = args.split_first()?;
    let result = match cmd.as_str() {
        "iface" if !hub => diff(args),
        "check" | "build" | "run" | "test" | "clean" => {
            let split = args.iter().position(|a| a == "--").unwrap_or(args.len());
            let (flags, rest) = args.split_at(split);
            let has = |key: &str| {
                flags
                    .iter()
                    .any(|f| f == key || f.split_once('=').is_some_and(|(k, _)| k == key))
            };
            let explicit = hub || has("--forge-manifest");
            if hub && flags.iter().any(|f| matches!(f.as_str(), "--help" | "-h")) {
                println!("{HELP}");
                return Some(0);
            }
            if has("--manifest-path") {
                if !explicit {
                    return None;
                }
                Err("cannot combine Forge Hub and --manifest-path".into())
            } else {
                if !explicit {
                    let text = fs::read_to_string("forge.toml").ok()?;
                    let active = match text.parse::<toml_edit::DocumentMut>() {
                        Ok(doc) => doc.contains_key("hub"),
                        Err(_) => text.lines().any(|l| l.trim_start().starts_with("[hub]")),
                    };
                    if !active {
                        return None;
                    }
                }
                run(cmd, flags, rest.get(1..).unwrap_or_default())
            }
        }
        _ if hub => Err(format!("unknown command {cmd:?}. See `forge hub --help`").into()),
        _ => return None,
    };
    Some(result.unwrap_or_else(|e| {
        eprintln!("forge hub: {e}");
        1
    }))
}

#[derive(Default)]
struct Options {
    allocator: allocator::AllocatorPolicy,
    jobs: usize,
    go_mode: Option<String>,
    release: bool,
    plan: bool,
    explain: bool,
    no_store: bool,
    no_lto: bool,
    require_inline: Vec<String>,
    check: bool,
}

fn run(cmd: &str, flags: &[String], args: &[String]) -> Result<i32> {
    let mut path = PathBuf::from("forge.toml");
    let mut selected = None;
    let mut all = false;
    let mut explicit = false;
    let mut opt = Options {
        check: cmd == "check",
        ..Default::default()
    };
    let mut alloc = vec![];
    let mut jobs = None;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let (key, inline) = flag
            .split_once('=')
            .map_or((flag.as_str(), None), |(k, v)| (k, Some(v)));
        let mut value = || {
            inline
                .or_else(|| it.next().map(String::as_str))
                .ok_or_else(|| format!("{key} needs a value"))
        };
        if inline.is_some()
            && !matches!(
                key,
                "--forge-manifest" | "--target" | "--bin" | "--go-mode" | "--allocator" | "--require-inline" | "-j" | "--jobs"
            )
        {
            return Err(format!("invalid Hub option {flag}").into());
        }
        match key {
            "--forge-manifest" if !explicit => {
                path = value()?.into();
                explicit = true
            }
            "--target" | "--bin" => selected = Some(value()?.to_owned()),
            "-j" | "--jobs" => jobs = Some(value()?),
            flag if flag.starts_with("-j") => jobs = Some(&flag[2..]),
            "--go-mode" if opt.go_mode.is_none() => opt.go_mode = Some(value()?.to_owned()),
            "--allocator" => alloc.push(Some(value()?.into())),
            "--release" => opt.release = true,
            "--explain-misses" => opt.explain = true,
            "--require-inline" => opt.require_inline.push(value()?.to_owned()),
            "--no-lto" => opt.no_lto = true,
            "--no-store" => opt.no_store = true,
            "--plan" => opt.plan = true,
            "--all-targets" => all = true,
            _ => return Err(format!("unsupported Hub option {flag}").into()),
        }
    }
    if !opt.require_inline.is_empty()
        && (!cfg!(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64"))) || !opt.release || opt.no_lto || opt.check || opt.plan || cmd == "clean")
    {
        return Err("--require-inline needs a macOS or Linux arm64 release link with LTO".into());
    }
    opt.jobs = jobs::limit(jobs)?;
    opt.allocator = allocator::resolve_policy(&alloc, env::var(allocator::ENV_ALLOCATOR).ok().as_deref())?;
    if opt.allocator == allocator::AllocatorPolicy::Auto {
        return Err("Hub requires an explicit allocator policy: system, forge or forge-hardened".into());
    }
    let path = path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))?;
    let path = wrapper::strip_verbatim(&path).to_owned();
    let base = path.parent().unwrap();
    let project: Project =
        toml_edit::de::from_str(&fs::read_to_string(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    let output = base.join("target/forge");
    if all && selected.is_some() {
        return Err("select either --all-targets or one target".into());
    }
    if project.hub.schema != 1 || !module_name(&project.hub.package) {
        return Err("invalid [hub] package or schema".into());
    }
    if cmd == "clean" {
        if opt.plan {
            return Err("clean does not support --plan".into());
        }
        return clean(&output, &path);
    }
    let targets = if all {
        project.targets.keys().collect()
    } else {
        vec![selected.as_ref().unwrap_or(&project.hub.default)]
    };
    let plans = targets
        .into_iter()
        .map(|n| project.plan(base, n, &opt))
        .collect::<Result<Vec<_>>>()?;
    if !opt.allocator.is_forge()
        && plans
            .iter()
            .any(|p| p.order.iter().any(|n| project.modules[n].zig_allocator == Some(true)))
    {
        return Err("zig_allocator requires --allocator=forge or --allocator=forge-hardened".into());
    }
    let mut status = 0;
    for plan in plans {
        if cmd == "test" && all && plan.product.kind != "bin" {
            continue;
        }
        if opt.plan {
            for n in &plan.order {
                let m = &project.modules[n];
                println!(
                    "{}: {} ({}) deps={:?} abi={}",
                    plan.name,
                    n,
                    m.lang,
                    m.deps,
                    plan.interfaces.get(n).map_or("entry", |i| &i.abi_hash)
                );
            }
            let linker = if let Some(client) = &plan.client {
                if client.php() {
                    "PHP FFI shared library"
                } else {
                    "Node-API v8 addon"
                }
            } else if blood::is_standalone(&project, &plan) {
                "Blood native"
            } else if plan.product.kind == "c-shared"
                || plan
                    .product
                    .entry
                    .as_ref()
                    .is_some_and(|n| project.modules[n].lang == "go")
            {
                "Go external"
            } else {
                "native"
            };
            println!(
                "{} {} ({}, {linker} link)",
                plan.product.kind,
                plan.name,
                opt.allocator.as_str()
            );
            continue;
        }
        fs::create_dir_all(&output)?;
        let _lock = crate::file_lock::LockedFile::exclusive(
            fs::File::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(output.join(".hub"))?,
        )?;
        let exe = build::execute(&project, &plan, &path, &output, &opt)?;
        drop(_lock);
        if matches!(cmd, "run" | "test") {
            if plan.product.kind != "bin" {
                return Err("run and test require a bin target".into());
            }
            let mut command = if let Some(client) = &plan.client {
                client.command(&exe)?
            } else {
                Command::new(exe)
            };
            let child = crate::child::status(command.args(args))?;
            #[cfg(unix)]
            let code = {
                use std::os::unix::process::ExitStatusExt;
                child.code().unwrap_or_else(|| 128 + child.signal().unwrap_or(1))
            };
            #[cfg(not(unix))]
            let code = child.code().unwrap_or(1);
            if code != 0 {
                status = code
            }
        }
    }
    Ok(status)
}

/// A Cargo profile or another manifest may also use target/forge.
fn clean(output: &Path, manifest: &Path) -> Result<i32> {
    let lock = output.join(".hub");
    if !lock.is_file() {
        return Ok(0);
    }
    let _lock = crate::file_lock::LockedFile::exclusive(fs::File::options().write(true).open(&lock)?)?;
    let host = output.join(wrapper::HOST_TARGET);
    for mode in ["dev", "release"] {
        let profile = host.join(mode);
        if !profile.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&profile)? {
            let entry = entry?;
            if entry.file_type()?.is_dir()
                && fs::read(entry.path().join(".manifest")).is_ok_and(|b| b == manifest.as_os_str().as_encoded_bytes())
            {
                fs::remove_dir_all(entry.path())?;
            }
        }
        let _ = fs::remove_dir(profile);
    }
    let _ = fs::remove_dir(host);
    if fs::read_dir(output)?.count() == 1 {
        #[cfg(windows)]
        drop(_lock);
        fs::remove_file(lock)?;
        fs::remove_dir(output)?;
    }
    Ok(0)
}
