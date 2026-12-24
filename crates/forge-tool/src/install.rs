//! `forge install --path DIR`: build via `forge build --release`, install binaries into `<root>/bin`,
//! and maintain Cargo's `.crates.toml`/`.crates2.json` tracking files; fall back to `cargo install` otherwise.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::file_lock::LockedFile;
use crate::front::{self, CargoArgs, Kind};

#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub path: PathBuf,
    pub root: Option<PathBuf>,
    pub build: Vec<String>,
    pub profile: String,
    pub target: Option<String>,
    pub features: BTreeSet<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub force: bool,
    pub no_track: bool,
}

impl Plan {
    pub fn new(cargo_args: &[String]) -> Option<Plan> {
        if cargo_args.first().map(String::as_str) != Some("install") {
            return None;
        }
        let mut plan = Plan {
            path: PathBuf::new(),
            root: None,
            build: vec!["build".into()],
            profile: "release".into(),
            target: None,
            features: BTreeSet::new(),
            all_features: false,
            no_default_features: false,
            force: false,
            no_track: false,
        };
        let (mut path, mut some_bin, mut all_bins) = (None, false, false);
        let mut it = cargo_args[1..].iter();
        while let Some(a) = it.next() {
            let (flag, inline) = match a.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
                _ => (a.as_str(), None),
            };
            // Following flags are not values (`--root --force` fails); only `--root=--force` names them.
            let mut value = || inline.clone().or_else(|| it.next().filter(|v| !v.starts_with('-') || v.as_str() == "-").cloned());
            match flag {
                "--path" if path.is_none() => path = Some(value()?),
                "--root" => plan.root = Some(PathBuf::from(value()?)),
                "--target" if plan.target.is_none() => {
                    let t = value()?;
                    plan.build.push(format!("--target={t}"));
                    plan.target = Some(t);
                }
                "--target-dir" => plan.build.push(format!("--target-dir={}", value()?)),
                "--profile" => plan.profile = value()?,
                "--debug" => plan.profile = "dev".into(),
                "--features" | "-F" => {
                    let v = value()?;
                    plan.features.extend(v.split([',', ' ']).filter(|f| !f.is_empty()).map(str::to_string));
                    plan.build.push(format!("--features={v}"));
                }
                "--bin" => {
                    plan.build.push(format!("--bin={}", value()?));
                    some_bin = true;
                }
                "--jobs" | "-j" => plan.build.push(format!("--jobs={}", value()?)),
                "--color" => plan.build.push(format!("--color={}", value()?)),
                _ if inline.is_some() => return None,
                "--all-features" => { plan.all_features = true; plan.build.push(a.clone()); }
                "--no-default-features" => { plan.no_default_features = true; plan.build.push(a.clone()); }
                "--bins" => all_bins = true,
                "--force" | "-f" => plan.force = true,
                "--no-track" => plan.no_track = true,
                "--offline" | "-q" | "--quiet" | "-v" | "--verbose" | "-vv" => plan.build.push(a.clone()),
                _ => return None,
            }
        }
        plan.path = PathBuf::from(path?);
        plan.build.push(if plan.profile == "release" { "--release".into() } else { format!("--profile={}", plan.profile) });
        if all_bins || !some_bin {
            plan.build.push("--bins".into());
        }
        plan.build.push(format!("--manifest-path={}", plan.path.join("Cargo.toml").display()));
        plan.build.push("--message-format=json-render-diagnostics".into());
        Some(plan)
    }

    fn for_path(mut self, toolchain: Option<&str>) -> Option<Self> {
        let manifest = front::read_manifest(&self.path)?;
        let name = manifest.get("package")?.get("name")?.as_str()?;
        if manifest.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
            let tc = front::find_toolchain(toolchain).ok()?;
            let metadata = front::workspace_metadata(&tc, &self.path.join("Cargo.toml"), &[]).ok()?;
            let package = metadata["packages"].as_array()?.iter().find(|p| p["name"] == name)?;
            self.build.push(format!("--package={}", package["id"].as_str()?));
        }
        let root = self.install_root()?;
        (self.no_track || Tracking::read(&root).is_some()).then_some(self)
    }

    fn install_root(&self) -> Option<PathBuf> {
        let cwd = std::env::current_dir().ok()?;
        if let Some(r) = &self.root {
            return Some(cwd.join(r));
        }
        if let Some(r) = std::env::var_os("CARGO_INSTALL_ROOT").filter(|r| !r.is_empty()) {
            return Some(cwd.join(r));
        }
        let cargo_home = crate::util::cargo_home(None)?;
        let package = cwd.join(&self.path);
        let dirs = package
            .ancestors()
            .chain(cwd.ancestors().take_while(|d| !package.starts_with(d)))
            .map(|d| d.join(".cargo"))
            .chain(std::iter::once(cargo_home.clone()));
        for dir in dirs {
            let text = match fs::read_to_string(front::config_file(&dir)) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            // Let Cargo resolve [install] or included config files.
            let doc = toml_edit::Document::parse(text).ok()?;
            if doc.contains_key("install") || doc.contains_key("include") {
                return None;
            }
        }
        Some(cargo_home)
    }
}

#[derive(Debug, PartialEq)]
struct Tracking {
    v1: BTreeMap<String, BTreeSet<String>>,
    v2: Value,
}

fn is_file_name(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!((parts.next(), parts.next()), (Some(std::path::Component::Normal(n)), None) if n == name)
}

fn parse_v1(text: &str) -> Option<BTreeMap<String, BTreeSet<String>>> {
    if text.trim().is_empty() {
        return Some(BTreeMap::new());
    }
    let doc = toml_edit::Document::parse(text).ok()?;
    if doc.as_table().len() != 1 {
        return None;
    }
    doc.get("v1")?
        .as_table()?
        .iter()
        .map(|(k, v)| {
            let bins = v.as_array()?.iter().map(|b| b.as_str().map(str::to_string)).collect::<Option<BTreeSet<_>>>()?;
            Some((k.to_string(), bins))
        })
        .collect()
}

impl Tracking {
    fn parse(v1: &str, v2: &str) -> Option<Tracking> {
        let v1 = parse_v1(v1)?;
        let v2: Value = if v2.trim().is_empty() { json!({ "installs": {} }) } else { serde_json::from_str(v2).ok()? };
        v2.get("installs").and_then(Value::as_object).is_some().then_some(Tracking { v1, v2 })
    }

    fn read(root: &Path) -> Option<Tracking> {
        let text = |name: &str| match fs::read_to_string(root.join(name)) {
            Ok(t) => Some(t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(String::new()),
            Err(_) => None,
        };
        Tracking::parse(&text(".crates.toml")?, &text(".crates2.json")?)
    }

    fn owner(&self, bin: &str) -> Option<&String> {
        self.v1.iter().find(|(_, bins)| bins.contains(bin)).map(|(k, _)| k)
    }

    fn record(&mut self, key: &str, bins: &BTreeSet<String>, info: Value, replaced: &[String], available: &BTreeSet<String>) -> Vec<String> {
        let mut stale = Vec::new();
        for old in replaced {
            if let Some(old_bins) = self.v1.get_mut(old) {
                // Only ever delete plain filenames inside `bin/`.
                stale.extend(old_bins.difference(available).filter(|b| is_file_name(b)).cloned());
                old_bins.retain(|b| available.contains(b));
            }
        }
        for owned in self.v1.values_mut() {
            owned.retain(|b| !bins.contains(b));
        }
        self.v1.retain(|_, owned| !owned.is_empty());
        self.v1.entry(key.to_string()).or_default().extend(bins.iter().cloned());
        let (v1, installs) = (&self.v1, self.v2["installs"].as_object_mut().unwrap());
        installs.insert(key.to_string(), info);
        installs.retain(|k, entry| {
            let Some(owned) = v1.get(k) else { return false };
            if let Some(obj) = entry.as_object_mut() && obj.contains_key("bins") {
                obj.insert("bins".into(), Value::Array(owned.iter().cloned().map(Value::String).collect()));
            }
            true
        });
        stale
    }

    fn v1_text(&self) -> String {
        let q = |s: &str| serde_json::to_string(s).unwrap();
        let mut out = String::from("[v1]\n");
        for (key, bins) in &self.v1 {
            let list: Vec<_> = bins.iter().map(|b| q(b)).collect();
            out.push_str(&format!("{} = [{}]\n", q(key), list.join(", ")));
        }
        out
    }

    fn v2_text(&self) -> String {
        serde_json::to_string(&self.v2).unwrap()
    }
}

pub fn package_of(id: &str) -> Option<(String, String, String)> {
    if let Some((front, source)) = id.strip_suffix(')').and_then(|s| s.split_once(" (")) {
        let (name, version) = front.split_once(' ')?;
        return Some((name.into(), version.into(), source.into()));
    }
    let (source, fragment) = id.rsplit_once('#')?;
    let (name, version) = match fragment.split_once('@') {
        Some((n, v)) => (n, v),
        None => (source.trim_end_matches('/').rsplit('/').next()?, fragment),
    };
    (!name.is_empty() && !version.is_empty()).then(|| (name.into(), version.into(), source.into()))
}

fn shown(key: &str) -> String {
    match package_of(key) {
        Some((name, version, source)) => {
            let source = source.strip_prefix("path+file://").map_or(source.clone(), url_path);
            format!("{name} v{version} ({source})")
        }
        None => key.to_string(),
    }
}

fn url_path(path: &str) -> String {
    let mut bytes = Vec::with_capacity(path.len());
    let mut rest = path.as_bytes();
    while let Some((&b, tail)) = rest.split_first() {
        let hex = (b == b'%')
            .then(|| tail.get(..2))
            .flatten()
            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
            .and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok());
        match hex {
            Some(decoded) => {
                bytes.push(decoded);
                rest = &tail[2..];
            }
            None => {
                bytes.push(b);
                rest = tail;
            }
        }
    }
    let path = String::from_utf8_lossy(&bytes).into_owned();
    match path.strip_prefix('/').filter(|p| cfg!(windows) && p.as_bytes().get(1) == Some(&b':')) {
        Some(drive) => drive.replace('/', "\\"),
        None => path,
    }
}

struct BuiltBinary {
    target: String,
    file: String,
    path: PathBuf,
}

fn built_binaries(messages: &str, manifest: &Path) -> (Option<String>, Vec<BuiltBinary>) {
    let (mut id, mut bins) = (None, Vec::new());
    for line in messages.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Ok(msg) = serde_json::from_str::<Value>(line) else { continue };
        let (Some(exe), Some(target)) = (msg["executable"].as_str(), msg.get("target")) else { continue };
        let is_bin = target["kind"].as_array().is_some_and(|k| k.iter().any(|v| v == "bin"));
        let same = msg["manifest_path"].as_str().and_then(|m| fs::canonicalize(m).ok()).is_some_and(|m| m == manifest);
        let exe = Path::new(exe);
        if let (true, true, Some(name), Some(file)) = (is_bin, same, target["name"].as_str(), exe.file_name().and_then(|n| n.to_str())) {
            id = msg["package_id"].as_str().map(str::to_string);
            bins.push(BuiltBinary { target: name.into(), file: file.into(), path: exe.into() });
        }
    }
    (id, bins)
}

fn executable_names(targets: &[Value], built: &[BuiltBinary], manifest: &toml_edit::Document<String>) -> Result<BTreeSet<String>, String> {
    let mut renamed = BTreeMap::new();
    if let Some(bins) = manifest.get("bin") {
        for bin in (0..).map_while(|i| bins.get(i)) {
            if let (Some(name), Some(file)) = (bin.get("name").and_then(|v| v.as_str()), bin.get("filename").and_then(|v| v.as_str())) {
                renamed.insert(name, file);
            }
        }
    }
    let mut suffixes = BTreeSet::new();
    for bin in built {
        let stem = renamed.get(bin.target.as_str()).copied().unwrap_or(&bin.target);
        let suffix = bin.file.strip_prefix(stem).ok_or_else(|| format!("cannot determine the executable suffix of {}", bin.file))?;
        suffixes.insert(suffix);
    }
    let mut names = BTreeSet::new();
    for target in targets {
        let Some(name) = target["name"].as_str() else { continue };
        let stem = match target["kind"][0].as_str() {
            Some("bin") => renamed.get(name).copied().unwrap_or(name),
            Some("example") if target["crate_types"][0] == "bin" => name,
            _ => continue,
        };
        names.extend(suffixes.iter().map(|suffix| format!("{stem}{suffix}")));
    }
    Ok(names)
}

fn rewrite(file: &mut File, text: &str) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    file.set_len(0)?;
    file.write_all(text.as_bytes())
}

fn same_build_config(cwd: &Path, package: &Path) -> bool {
    let has_config = |start: &Path, other: &Path| {
        start.ancestors().take_while(|dir| !other.starts_with(dir)).any(|dir| {
            ["config", "config.toml"].iter().any(|name| dir.join(".cargo").join(name).try_exists().unwrap_or(true))
        })
    };
    !has_config(cwd, package) && !has_config(package, cwd)
}

pub fn run(parsed: &mut CargoArgs) -> Option<i32> {
    if std::env::var_os("FORGE_CARGO_INSTALL").is_some() {
        return None;
    }
    let (global, command) = parsed.cargo.split_at(parsed.subcommand_at);
    if (!global.is_empty() && parsed.config_args.directory.is_none())
        || global.iter().any(|a| matches!(a.as_str(), "--locked" | "--frozen"))
    {
        return None;
    }
    let plan = Plan::new(command)?;
    let cwd = front::invocation_dir(parsed);
    let package = crate::deps::workspace_path(&cwd, &plan.path);
    if !global.is_empty() || !same_build_config(&cwd, &package) {
        let workspace = front::find_toolchain_in(parsed.toolchain.as_deref(), &cwd)
            .ok()
            .and_then(|tc| front::workspace_metadata(&tc, &package.join("Cargo.toml"), &parsed.config_args.overrides).ok())
            .and_then(|m| m["workspace_root"].as_str().map(PathBuf::from))
            .or_else(|| front::workspace_root(&package));
        if workspace.is_some_and(|root| root.join("Cargo.lock").is_file()) {
            parsed.cargo.push("--locked".into());
        }
        return None;
    }
    let plan = plan.for_path(parsed.toolchain.as_deref())?;
    let root = plan.install_root()?;
    let build = CargoArgs {
        toolchain: parsed.toolchain.clone(),
        subcommand: Some("build".into()),
        cargo: plan.build.clone(),
        llvm: parsed.llvm,
        unwind: parsed.unwind,
        no_store: parsed.no_store,
        host_macros: parsed.host_macros,
        no_llvm_fallback: parsed.no_llvm_fallback,
        explain_misses: parsed.explain_misses,
        quiet: parsed.quiet,
        offline: parsed.offline,
        profile: plan.profile.clone(),
        targets: plan.target.iter().cloned().collect(),
        config_args: parsed.config_args.clone(),
        power: parsed.power.clone(),
        jobs: parsed.jobs.clone(),
        subcommand_at: 0,
        project: Some(plan.path.clone()),
        timings_log: parsed.timings_log.clone(),
    };
    let built = front::run_cargo(&build, Kind::Codegen, true);
    if built.code != 0 {
        return Some(built.code);
    }
    Some(match install(&plan, &root, &built.stdout, &built.rustc_version, parsed) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            101
        }
    })
}

fn install(plan: &Plan, root: &Path, messages: &str, rustc_version: &str, parsed: &CargoArgs) -> Result<(), String> {
    let quiet = parsed.quiet;
    let status = |what: &str, msg: &str| {
        if !quiet {
            eprintln!("{what:>12} {msg}");
        }
    };
    let manifest = fs::canonicalize(plan.path.join("Cargo.toml")).map_err(|e| format!("{}: {e}", plan.path.display()))?;
    let (id, bins) = built_binaries(messages, &manifest);
    let (name, version, source) = id.as_deref().and_then(package_of).ok_or("no binaries are available for install using the selected features")?;
    let key = format!("{name} {version} ({source})");
    let names: BTreeSet<String> = bins.iter().map(|b| b.file.clone()).collect();

    let dst = root.join("bin");
    fs::create_dir_all(&dst).map_err(|e| format!("failed to create `{}`: {e}", dst.display()))?;
    let open = |name: &str| OpenOptions::new().read(true).write(true).create(true).truncate(false).open(root.join(name)).map_err(|e| format!("{}: {e}", root.join(name).display()));
    let (mut files, mut tracking) = (None, None);
    if !plan.no_track {
        let lock = |file| LockedFile::exclusive(file).map_err(|e| format!("failed to lock `{}`: {e}", root.display()));
        let (mut f1, mut f2) = (lock(open(".crates.toml")?)?, lock(open(".crates2.json")?)?);
        let (mut t1, mut t2) = (String::new(), String::new());
        f1.read_to_string(&mut t1).and_then(|_| f2.read_to_string(&mut t2)).map_err(|e| format!("{}: {e}", root.display()))?;
        tracking = Some(Tracking::parse(&t1, &t2).ok_or_else(|| format!("cannot read the installed-package list in `{}`", root.display()))?);
        files = Some((f1, f2));
    }

    let same_package = |k: &str| package_of(k).is_some_and(|(n, _, s)| n == name && s == source);
    let replaces_package = |k: &str, owned: &BTreeSet<String>| {
        same_package(k) || (plan.force && package_of(k).is_some_and(|(n, _, _)| n == name) && !owned.is_disjoint(&names))
    };
    let replaced: Vec<String> = tracking
        .as_ref()
        .map(|t| t.v1.iter().filter(|(k, owned)| replaces_package(k, owned)).map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    for bin in &names {
        if !dst.join(bin).exists() {
            continue;
        }
        match tracking.as_ref().and_then(|t| t.owner(bin)) {
            Some(owner) if same_package(owner) => {}
            _ if plan.force => {}
            Some(owner) => return Err(format!("binary `{bin}` already exists in destination as part of `{}`\nAdd --force to overwrite", shown(owner))),
            None => return Err(format!("binary `{bin}` already exists in destination\nAdd --force to overwrite")),
        }
    }
    let mut available = names.clone();
    if let Some(t) = &tracking && replaced.iter().any(|k| !t.v1[k].is_subset(&names)) {
        let tc = front::find_toolchain(parsed.toolchain.as_deref())?;
        let metadata = front::workspace_metadata(&tc, &plan.path.join("Cargo.toml"), &parsed.config_args.overrides)?;
        let targets = metadata["packages"]
            .as_array()
            .and_then(|pkgs| pkgs.iter().find(|p| p["id"].as_str() == id.as_deref()))
            .and_then(|p| p["targets"].as_array())
            .ok_or_else(|| format!("cargo metadata did not list targets for {key}"))?;
        let doc = front::read_manifest(&plan.path).ok_or_else(|| format!("cannot read {}", manifest.display()))?;
        available.extend(executable_names(targets, &bins, &doc)?);
    }
    for BuiltBinary { file: bin, path: exe, .. } in &bins {
        let to = dst.join(bin);
        status(if to.exists() { "Replacing" } else { "Installing" }, &to.display().to_string());
        let tmp = dst.join(format!(".forge-install-{}-{bin}", std::process::id()));
        let _ = fs::remove_file(&tmp);
        fs::copy(exe, &tmp).and_then(|_| fs::rename(&tmp, &to)).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("failed to copy `{}` to `{}`: {e}", exe.display(), to.display())
        })?;
    }
    if let (Some(mut tracking), Some((mut f1, mut f2))) = (tracking, files) {
        let target = plan.target.clone().or_else(|| rustc_version.lines().find_map(|l| l.strip_prefix("host: ")).map(str::to_string));
        let info = json!({
            "version_req": Value::Null,
            "bins": names.iter().collect::<Vec<_>>(),
            "features": plan.features.iter().collect::<Vec<_>>(),
            "all_features": plan.all_features,
            "no_default_features": plan.no_default_features,
            "profile": plan.profile,
            "target": target,
            "rustc": rustc_version,
        });
        for stale in tracking.record(&key, &names, info, &replaced, &available) {
            let _ = fs::remove_file(dst.join(stale));
        }
        rewrite(&mut f1, &tracking.v1_text())
            .and_then(|_| rewrite(&mut f2, &tracking.v2_text()))
            .map_err(|e| format!("failed to write the installed-package list in `{}`: {e}", root.display()))?;
    }
    let exes = names.iter().map(|b| format!("`{b}`")).collect::<Vec<_>>().join(", ");
    let exes = format!("(executable{} {exes})", if names.len() == 1 { "" } else { "s" });
    match replaced.first() {
        Some(old) => status("Replaced", &format!("package `{}` with `{}` {exes}", shown(old), shown(&key))),
        None => status("Installed", &format!("package `{}` {exes}", shown(&key))),
    }
    if !quiet && !std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d == dst)) {
        eprintln!("warning: be sure to add `{}` to your PATH to be able to run the installed binaries", dst.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(s: &str) -> Option<Plan> { Plan::new(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>()) }

    fn mk_pkg(dir: &Path, name: &str, ver: &str, bins: &[&str]) -> PathBuf {
        let proj = dir.join(name);
        fs::create_dir_all(proj.join("src/bin")).unwrap();
        fs::write(proj.join("Cargo.toml"), format!("[package]\nname='{name}'\nversion='{ver}'\nedition='2021'\n")).unwrap();
        for b in bins { fs::write(proj.join(format!("src/bin/{b}.rs")), "fn main() {}").unwrap(); }
        proj
    }

    fn artifact_msg(tc: &front::Toolchain, manifest: &Path, exe_dir: &Path, name: &str, suffix: &str, body: &str) -> String {
        let id = front::workspace_metadata(tc, manifest, &[]).unwrap()["packages"][0]["id"].clone();
        fs::create_dir_all(exe_dir).unwrap();
        let exe = exe_dir.join(format!("{name}{suffix}"));
        fs::write(&exe, body).unwrap();
        json!({"reason":"compiler-artifact","package_id":id,"manifest_path":manifest,"target":{"kind":["bin"],"name":name},"executable":exe}).to_string()
    }

    #[test]
    fn plan_parsing_and_package_ids() {
        let p = plan("install --path app --root /r --target aarch64-apple-darwin -F a,b --features=c --bin x -j 4 -q --force").unwrap();
        assert_eq!((p.path.as_path(), p.root.as_deref(), p.force, p.no_track, p.profile.as_str()), (Path::new("app"), Some(Path::new("/r")), true, false, "release"));
        assert_eq!(p.build.join(" ").replace(std::path::MAIN_SEPARATOR, "/"), "build --target=aarch64-apple-darwin --features=a,b --features=c --bin=x --jobs=4 -q --release --manifest-path=app/Cargo.toml --message-format=json-render-diagnostics");
        assert_eq!(p.features.iter().map(String::as_str).collect::<Vec<_>>(), ["a", "b", "c"]);
        let dev = plan("install --path=. --debug --no-track").unwrap();
        assert!(dev.no_track && dev.build.join(" ").replace(std::path::MAIN_SEPARATOR, "/") == "build --profile=dev --bins --manifest-path=./Cargo.toml --message-format=json-render-diagnostics");
        for flags in ["--bins --bin x", "--bin x --bins", "--bins --bins --bin x"] {
            let p = plan(&format!("install --path app {flags}")).unwrap();
            assert!(p.build.iter().filter(|a| a.as_str() == "--bins").count() == 1 && p.build.iter().any(|a| a == "--bin=x"));
        }
        assert_eq!((plan("install --path . --profile fast").unwrap().profile.as_str(), plan("install --path . --root=--force").unwrap().root.as_deref(), plan("install --path=-app").unwrap().path.as_path()), ("fast", Some(Path::new("--force")), Path::new("-app")));
        for reject in ["install --path . --root --force", "install --path . --root -q", "install --path --force", "install ripgrep", "install", "install --path . --locked", "install --path . --example ex", "install --git https://example.com/x", "install --path . extra", "install --path . --force=yes", "install --path . --path other", "install --path", "build --path .", "--config x=1 install --path ."] {
            assert_eq!(plan(reject), None, "{reject}");
        }
        for (id, exp) in [
            ("path+file:///x/realworld#0.1.0", Some("realworld 0.1.0 (path+file:///x/realworld)")), ("path+file:///x/dir#app@1.2.3", Some("app 1.2.3 (path+file:///x/dir)")),
            ("app 1.2.3 (path+file:///x/dir)", Some("app 1.2.3 (path+file:///x/dir)")), ("registry+https://github.com/rust-lang/crates.io-index#rg@14.0.0", Some("rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)")), ("nonsense", None),
        ] { assert_eq!(package_of(id).map(|(n, v, s)| format!("{n} {v} ({s})")).as_deref(), exp); }
        for (k, exp) in [
            ("app 1.2.3 (path+file:///x/dir)", "app v1.2.3 (/x/dir)"), ("app 1.2.3 (path+file:///x/my%20dir%2525)", "app v1.2.3 (/x/my dir%25)"),
            ("app 1.2.3 (path+file:///x/100%zz%+1)", "app v1.2.3 (/x/100%zz%+1)"),
            ("app 1.2.3 (path+file:///C:/my%20dir/app)", if cfg!(windows) { r"app v1.2.3 (C:\my dir\app)" } else { "app v1.2.3 (/C:/my dir/app)" }),
        ] { assert_eq!(shown(k), exp); }
    }

    #[test]
    fn partial_upgrade_and_cross_source_force_installs() {
        let tc = front::find_toolchain(None).unwrap();
        let tmp = crate::private_tmp::PrivateDir::new("install-scenarios").unwrap();
        let proj = mk_pkg(tmp.path(), "app", "1.0.0", &["alpha", "beta"]);
        #[cfg(unix)]
        let proj = { let l = tmp.path().join("linked"); std::os::unix::fs::symlink(proj, &l).unwrap(); l };
        let (manifest, root) = (proj.join("Cargo.toml"), tmp.path().join("r1"));
        let args = ["install".into(), "--path".into(), proj.to_str().unwrap().into()];
        let (p, parsed) = (Plan::new(&args).unwrap(), front::parse_cargo_args(&args));
        let (alpha, beta) = (artifact_msg(&tc, &manifest, tmp.path(), "alpha", ".efi", "alpha"), artifact_msg(&tc, &manifest, tmp.path(), "beta", ".efi", "beta"));
        install(&p, &root, &format!("{alpha}\n{beta}"), "", &parsed).unwrap();
        install(&p, &root, &alpha, "", &parsed).unwrap();
        assert!(fs::read_to_string(root.join("bin/beta.efi")).unwrap() == "beta" && Tracking::read(&root).unwrap().owner("beta.efi").is_some());

        for b in ["alpha.rs", "beta.rs"] { fs::remove_file(proj.join("src/bin").join(b)).unwrap(); }
        fs::write(&manifest, "[package]\nname='app'\nversion='2.0.0'\nedition='2021'\n").unwrap();
        fs::write(proj.join("src/bin/gamma.rs"), "fn main() {}").unwrap();
        install(&p, &root, &artifact_msg(&tc, &manifest, tmp.path(), "gamma", ".efi", "gamma"), "", &parsed).unwrap();
        let tr = Tracking::read(&root).unwrap();
        assert!(!root.join("bin/alpha.efi").exists() && !root.join("bin/beta.efi").exists() && fs::read_to_string(root.join("bin/gamma.efi")).unwrap() == "gamma" && tr.owner("alpha.efi").is_none() && tr.v1.len() == 1);

        let reg = "foo 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)";
        let foo = mk_pkg(tmp.path(), "foo", "1.0.0", &["foo", "extra"]);
        let msg = artifact_msg(&tc, &foo.join("Cargo.toml"), &tmp.path().join("built"), "foo", "", "local-foo");
        let cases: &[(&str, &[&str], &[&str], &[&str], &[&str])] = &[
            ("r2", &["foo-cli"], &[], &["foo-cli"], &[]),
            ("r3", &["extra", "foo", "foo-cli"], &["--bin", "foo"], &["extra"], &["foo-cli"]),
        ];
        for &(tag, init, extra_args, kept, dropped) in cases {
            let r = tmp.path().join(tag);
            fs::create_dir_all(r.join("bin")).unwrap();
            for b in init { fs::write(r.join("bin").join(b), format!("reg-{b}")).unwrap(); }
            let list = init.iter().map(|b| format!("\"{b}\"")).collect::<Vec<_>>().join(", ");
            fs::write(r.join(".crates.toml"), format!("[v1]\n\"{reg}\" = [{list}]\n")).unwrap();
            fs::write(r.join(".crates2.json"), format!(r#"{{"installs":{{"{reg}":{{"version_req":null,"bins":[{list}],"profile":"release"}}}}}}"#)).unwrap();
            let a: Vec<String> = ["install", "--path", foo.to_str().unwrap()].into_iter().chain(extra_args.iter().copied()).chain(["--force"]).map(String::from).collect();
            install(&Plan::new(&a).unwrap(), &r, &msg, "", &front::parse_cargo_args(&a)).unwrap();
            let tr = Tracking::read(&r).unwrap();
            assert!(fs::read_to_string(r.join("bin/foo")).unwrap() == "local-foo" && tr.owner("foo").is_some_and(|k| k != reg) && tr.v1.len() == 2);
            for k in kept { assert_eq!((fs::read_to_string(r.join("bin").join(k)).unwrap(), tr.owner(k).map(String::as_str)), (format!("reg-{k}"), Some(reg))); }
            for d in dropped { assert!(!r.join("bin").join(d).exists() && tr.owner(d).is_none()); }
        }
    }

    #[test]
    fn tracking_updates_multiline_toml_and_path_traversal_safety() {
        let (k1, k2, rg) = ("app 1.0.0 (path+file:///x/app)", "app 2.0.0 (path+file:///x/app)", "rg 14.0.0 (registry+https://github.com/rust-lang/crates.io-index)");
        let set = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
        let mut t = Tracking::parse("", "").unwrap();
        assert_eq!((t.v1_text().as_str(), t.v2_text().as_str()), ("[v1]\n", r#"{"installs":{}}"#));
        for bin in ["alpha", "beta"] { let b = set(&[bin]); assert!(t.record(k1, &b, json!({"bins":[bin]}), &[], &b).is_empty()); }
        let avail = t.v1[k1].clone();
        assert!(t.record(k2, &set(&["beta"]), json!({"bins":["beta"]}), &[k1.to_string()], &avail).is_empty());
        assert_eq!((&t.v1[k1], &t.v1[k2]), (&set(&["alpha"]), &set(&["beta"])));

        let ml = Tracking::parse(&format!("[v1]\n\"{k1}\" = [\n    \"app\",\n    \"app-extra\",\n]\n"), &format!(r#"{{"installs":{{"{k1}":{{"version_req":null,"bins":["app","app-extra"],"profile":"release"}}}}}}"#)).unwrap();
        assert_eq!(ml.owner("app-extra").map(String::as_str), Some(k1));

        let v1 = format!("[v1]\n\"{k1}\" = [\"app\", \"old\"]\n\"{rg}\" = [\"rg\"]\n");
        let v2 = format!(r#"{{"installs":{{"{k1}":{{"version_req":null,"bins":["app","old"],"profile":"release"}},"{rg}":{{"version_req":null,"bins":["rg"],"profile":"release"}}}},"future":1}}"#);
        let mut t = Tracking::parse(&v1, &v2).unwrap();
        assert_eq!((t.v1_text(), t.owner("rg").map(String::as_str), t.owner("nope")), (v1, Some(rg), None));
        let bins = set(&["app", "rg"]);
        assert_eq!(t.record(k2, &bins, json!({"version_req":null,"bins":["app","rg"],"profile":"release"}), &[k1.to_string()], &bins), ["old"]);
        assert!(t.v1_text() == format!("[v1]\n\"{k2}\" = [\"app\", \"rg\"]\n") && serde_json::from_str::<Value>(&t.v2_text()).unwrap()["future"] == json!(1));

        let mut evil = Tracking::parse(&format!("[v1]\n\"{k1}\" = [\"app\", \"../../x\", \"/etc/x\", \"a/b\", \"ok\"]\n"), "").unwrap();
        let app = set(&["app"]);
        assert_eq!(evil.record(k2, &app, json!({"bins":["app"]}), &[k1.to_string()], &app), ["ok"]);
        assert!(is_file_name("rg") && is_file_name("rg.exe") && ["", ".", "..", "../x", "a/b", "/x", "a/"].iter().all(|b| !is_file_name(b)));
        for (a, b) in [("[v1]\n[v2]\n", ""), ("[v1]\nkey = 1\n", ""), ("[v2]\n", ""), ("[v1]\n", "{}")] { assert_eq!(Tracking::parse(a, b), None); }
    }

    #[test]
    fn config_matching_and_locked_fallback() {
        let tmp = crate::private_tmp::PrivateDir::new("install-config").unwrap();
        let dir = tmp.path().canonicalize().unwrap();
        let (caller, app) = (dir.join("caller"), dir.join("app"));
        for d in [dir.join(".cargo"), caller.clone(), app.join("src")] { fs::create_dir_all(d).unwrap(); }
        for (rel, body) in [(".cargo/config.toml", ""), ("Cargo.toml", "[workspace]\nmembers=['app']\n"), ("app/Cargo.toml", "[package]\nname='app'\nversion='1.0.0'\n"), ("app/src/main.rs", "fn main() {}")] {
            fs::write(dir.join(rel), body).unwrap();
        }
        let pkg = crate::deps::workspace_path(&caller, Path::new("../app"));
        assert!(same_build_config(&caller, &crate::deps::workspace_path(&caller, &app)) && same_build_config(&caller, &pkg));
        fs::create_dir_all(app.join(".cargo")).unwrap();
        fs::write(app.join(".cargo/config"), "[env]\nORIGIN='package'\n").unwrap();
        assert!(!same_build_config(&caller, &pkg));

        let args = ["-C", caller.to_str().unwrap(), "install", "--path", "../app"].map(String::from);
        let mut parsed = front::parse_cargo_args(&args);
        assert!(run(&mut parsed).is_none() && parsed.cargo == args);
        fs::write(dir.join("Cargo.lock"), "version = 4\n").unwrap();
        for mut p in [front::parse_cargo_args(&args), front::parse_cargo_args(&["install", "--path", app.to_str().unwrap()].map(String::from))] {
            assert!(run(&mut p).is_none() && p.cargo.last().unwrap() == "--locked");
        }
        #[cfg(unix)]
        {
            fs::create_dir_all(dir.join("parent/.cargo")).unwrap();
            fs::write(dir.join("parent/.cargo/config.toml"), "").unwrap();
            std::os::unix::fs::symlink(&app, dir.join("parent/link")).unwrap();
            assert!(!same_build_config(&dir, &crate::deps::workspace_path(&dir, Path::new("parent/link"))));
        }
    }
}
