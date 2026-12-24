//! `forge doctor`: check installation health and print actionable fixes.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::front::{self, Marker, Source, Toolchain, project_toolchain};
use crate::store::{self, ResolvedStore, Store, human};
use crate::wrapper::{self, HOST_TARGET};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug)]
pub struct Check {
    level: Level,
    what: &'static str,
    found: String,
    fix: Option<String>,
}

impl Check {
    fn new(level: Level, what: &'static str, found: impl Into<String>) -> Check {
        Check { level, what, found: found.into(), fix: None }
    }

    fn fix(mut self, fix: impl Into<String>) -> Check {
        self.fix = Some(fix.into());
        self
    }
}

impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<9}  {}", self.what, self.found)?;
        match &self.fix {
            Some(fix) => write!(f, "\n           {fix}"),
            None => Ok(()),
        }
    }
}

fn on_path(name: &str) -> Option<PathBuf> {
    let dirs: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
    #[cfg(unix)]
    return crate::native_cache::find(&dirs, name.as_ref());
    #[cfg(not(unix))]
    dirs.iter().map(|d| d.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))).find(|p| p.is_file())
}

fn path_hint(dir: &Path) -> String {
    let dir = dir.display();
    if cfg!(windows) {
        return format!("$env:Path = \"{dir};$env:Path\"");
    }
    match std::env::var("SHELL").unwrap_or_default().rsplit('/').next() {
        Some("fish") => format!("fish_add_path --move {dir}"),
        Some(sh @ ("zsh" | "bash")) => format!("export PATH=\"{dir}:$PATH\"   # in ~/.{sh}rc"),
        _ => format!("export PATH=\"{dir}:$PATH\"   # in your shell's profile"),
    }
}

pub fn install_hint(toolchain: &str) -> String {
    format!("rustup toolchain install {toolchain} --profile minimal")
}

pub fn forge_on_path() -> Option<Check> {
    const WHAT: &str = "PATH";
    let home = store::forge_home();
    let bin_name = crate::self_update::installed_bin_name(&home);
    let bin = home.join("bin");
    let installed = bin.join(crate::self_update::bin_file_name(&bin_name));
    let installed_here = installed.is_file();
    let same = |a: &Path, b: &Path| a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    let running = |found: &Path| std::env::current_exe().is_ok_and(|exe| same(found, &exe));
    let setup_cmd = format!("{bin_name} setup");
    let is_default = bin_name == crate::self_update::DEFAULT_BIN_NAME;
    Some(match on_path(&bin_name) {
        Some(found) if installed_here && same(&found, &installed) => Check::new(Level::Pass, WHAT, found.display().to_string()),
        Some(found) if installed_here && running(&found) => {
            Check::new(Level::Pass, WHAT, format!("{} (this forge; `{setup_cmd}` keeps a copy in {})", found.display(), bin.display()))
        }
        Some(found) if installed_here => {
            let alias = crate::self_update::ALIAS_BIN_NAME;
            let alias_note = if is_default {
                let alias_installed = bin.join(crate::self_update::bin_file_name(alias));
                on_path(alias)
                    .filter(|r| same(r, &installed) || (alias_installed.is_file() && same(r, &alias_installed)))
                    .map(|r| format!(" (`{alias}` resolves to {})", r.display()))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            Check::new(Level::Warn, WHAT, format!("`{bin_name}` is {}, not {}{alias_note}", found.display(), installed.display()))
                .fix(path_hint(&bin))
        }
        None if installed_here => Check::new(Level::Warn, WHAT, format!("{} is not on PATH", bin.display())).fix(path_hint(&bin)),
        Some(found) if running(&found) => Check::new(Level::Pass, WHAT, format!("{} (not installed by `{setup_cmd}`)", found.display())),
        Some(found) => Check::new(Level::Warn, WHAT, format!("`{bin_name}` is {}, another program", found.display())).fix(setup_cmd),
        None => Check::new(Level::Warn, WHAT, format!("no `{bin_name}` on PATH")).fix(setup_cmd),
    })
}

#[cfg(not(unix))]
pub fn ccache() -> Option<Check> {
    None
}

#[cfg(unix)]
pub fn ccache() -> Option<Check> {
    const WHAT: &str = "ccache";
    let built_in = |why: &str| Check::new(Level::Pass, WHAT, format!("{why}: C and C++ objects are cached in {}", crate::native_objects::default_root().display()));
    let setting = std::env::var_os("FORGE_NATIVE_CACHE");
    Some(if setting.as_deref() == Some(std::ffi::OsStr::new("0")) {
        Check::new(Level::Pass, WHAT, "off (FORGE_NATIVE_CACHE=0)")
    } else if setting.as_deref() == Some(std::ffi::OsStr::new("1")) {
        built_in("not used (FORGE_NATIVE_CACHE=1)")
    } else if let Some(found) = on_path("ccache") {
        Check::new(Level::Pass, WHAT, found.display().to_string())
    } else {
        built_in("not on PATH")
    })
}

fn first_line(version: &str) -> &str {
    version.lines().next().unwrap_or("?")
}

fn toolchain(tc: &Result<Toolchain, String>, marker: Option<&Marker>, explicit: bool) -> Check {
    const WHAT: &str = "toolchain";
    let install = format!("rustup toolchain install {}, then build the plugin and run `forge setup`", crate::self_update::STABLE_TOOLCHAIN);
    if let Some(pinned) = marker.and_then(|m| m.toolchain.as_deref())
        && !explicit
        && !front::toolchain_chosen()
        && let Some(tool) = front::missing_tool(&front::rustup_home(), pinned)
    {
        return Check::new(Level::Fail, WHAT, format!("the pinned {pinned} has no working {tool}"))
            .fix(format!("rustup toolchain uninstall {pinned} && {}", install_hint(pinned)));
    }
    let tc = match tc {
        Ok(tc) => tc,
        Err(why) => return Check::new(Level::Fail, WHAT, why).fix(install),
    };
    let name = tc.name().unwrap_or_else(|| tc.rustc.display().to_string());
    let why = match tc.source {
        Source::ForgeCargo => "FORGE_CARGO",
        Source::Argument => "+toolchain",
        Source::Env => "RUSTUP_TOOLCHAIN",
        Source::Project => "project rust-toolchain",
        Source::Default => "rustup default",
        Source::Marker => "pinned by `forge setup`",
        Source::Plugin => "the one the plugin links against",
        Source::Nightly => "floating",
        Source::Rustup => "rustup's choice",
        Source::Path => "PATH / environment",
    };
    let found = format!("{name} ({why}): {}", first_line(&tc.version));
    if let Some(why) = front::host_mismatch(tc.host()) {
        return Check::new(Level::Fail, WHAT, format!("{found}: {why}")).fix(install);
    }
    let floating = matches!(name.as_str(), "nightly" | "stable" | "beta");
    let pinned = marker.and_then(|m| m.toolchain.as_deref());
    if (matches!(tc.source, Source::Marker | Source::Project) && !floating)
        || tc.source.chosen()
        || (tc.source == Source::Path && pinned.is_none())
        || (tc.source == Source::Default && (!floating || pinned.is_some_and(|p| front::toolchain_installed(&front::rustup_home(), p))))
    {
        return Check::new(Level::Pass, WHAT, found);
    }
    match pinned {
        Some(p) if p != name => Check::new(Level::Warn, WHAT, format!("{found}; the pinned {p} is not installed")).fix(install_hint(p)),
        _ => Check::new(Level::Warn, WHAT, format!("{found}; no pinned toolchain, `rustup update` can disable the plugin")).fix("forge setup"),
    }
}

fn project(tc: &Toolchain, dir: &Path) -> Option<Check> {
    const WHAT: &str = "project";
    let (file, channel) = project_toolchain(dir)?;
    let name = tc.name().unwrap_or_default();
    let found = format!("{} asks for {channel}", file.display());
    let matches_release = tc.release().is_some_and(|r| channel == r || channel == format!("{r}-{HOST_TARGET}"));
    Some(if channel == name || channel == format!("{name}-{HOST_TARGET}") || matches_release {
        Check::new(Level::Pass, WHAT, found)
    } else {
        Check::new(Level::Warn, WHAT, format!("{found}; `forge` builds with {}", if name.is_empty() { first_line(&tc.version) } else { &name }))
            .fix(format!("`forge +{channel} build` uses the project's (with LLVM, unless it is the plugin's rustc)"))
    })
}

fn cargo(build: &Path, pass_through: &Path, rustup: &Path) -> Option<Check> {
    if !pass_through.is_file() || front::same_program(pass_through, build) || front::same_program(pass_through, rustup) {
        return None;
    }
    let found = format!(
        "`forge build` and the other compiling commands run {}; `forge clean`, `forge metadata` and other cargo commands run {}, which is not rustup's proxy",
        build.display(),
        pass_through.display()
    );
    Some(Check::new(Level::Warn, "cargo", found).fix("set FORGE_CARGO to the cargo every `forge` command should run"))
}

fn plugin_label(path: &Path) -> String {
    if let Some(tc) = Marker::read(path).and_then(|m| m.toolchain) {
        return tc;
    }
    if let Some(parent) = path.parent().and_then(Path::file_name).and_then(|n| n.to_str()) && parent != "backend" {
        return parent.to_owned();
    }
    path.display().to_string()
}

/// Only suggest `rm -r` on a per-toolchain slot inside `backend/`, never a shared directory.
fn foreign_remove_cmd(foreign: &Path) -> String {
    if let Some(dir) = foreign.parent() && dir.parent().and_then(Path::file_name).is_some_and(|n| n == "backend") {
        return format!("rm -r {}", dir.display());
    }
    let marker = front::version_marker(foreign);
    if marker.is_file() { format!("rm {} {}", foreign.display(), marker.display()) } else { format!("rm {}", foreign.display()) }
}

const BUILD_PLUGIN: &str = "cargo build --release -p rustc_codegen_forge -p forge-tool && target/release/forge setup   # in Forge's checkout";

fn missing_plugin_fix(channel: &str) -> &'static str {
    match channel {
        "stable" | "nightly" => "forge setup   # downloads this release's backend and checks it",
        _ => BUILD_PLUGIN,
    }
}

fn missing_plugin_found(forge_home_set: bool) -> &'static str {
    if forge_home_set {
        "not installed under FORGE_HOME: everything is compiled with LLVM (use FORGE_STORE to move only the build store)"
    } else {
        "not installed: everything is compiled with LLVM"
    }
}

fn missing_backend_check(path: &Path) -> Check {
    let fix = if path.is_dir() {
        format!("set FORGE_BACKEND to a {} file or backend directory, or unset it", front::PLUGIN)
    } else {
        BUILD_PLUGIN.to_string()
    };
    Check::new(Level::Fail, "plugin", front::forge_backend_error(path)).fix(fix)
}

fn plugin(tc: &Result<Toolchain, String>, plugin: Option<&Path>, marker: Option<&Marker>, others: &[PathBuf]) -> Check {
    const WHAT: &str = "plugin";
    let Some(plugin) = plugin else {
        return match std::env::var_os("FORGE_BACKEND") {
            Some(p) => missing_backend_check(Path::new(&p)),
            None => Check::new(Level::Fail, WHAT, missing_plugin_found(std::env::var_os("FORGE_HOME").is_some_and(|v| !v.is_empty())))
                .fix(missing_plugin_fix(&crate::self_update::BuildInfo::current().channel)),
        };
    };
    let path = plugin.display();
    if let Some(why) = front::untrusted_plugin(plugin) {
        let level = if front::allow_untrusted_plugin() { Level::Warn } else { Level::Fail };
        return Check::new(level, WHAT, why)
            .fix("make the plugin and its directories writable by you only (chmod go-w), or set FORGE_ALLOW_UNTRUSTED_BACKEND=1");
    }
    let Ok(tc) = tc else { return Check::new(Level::Fail, WHAT, format!("{path}: no rustc to load it")) };
    if let Some(why) = front::plugin_mismatch(plugin, tc) {
        let check = Check::new(Level::Fail, WHAT, format!("{path}: {why}"));
        if marker.is_some_and(|m| m.built_for(tc)) {
            return check.fix("forge setup");
        }
        return match marker.and_then(|m| m.toolchain.as_deref()) {
            Some(_) if tc.source.chosen() => check.fix("build without selecting a toolchain (+toolchain, RUSTUP_TOOLCHAIN, FORGE_CARGO) to use the plugin's"),
            Some(pinned) if Some(pinned) != tc.name().as_deref() => check.fix(install_hint(pinned)),
            _ => check.fix(BUILD_PLUGIN),
        };
    }
    let extra = if others.is_empty() {
        String::new()
    } else {
        let labels: Vec<String> = others.iter().map(|p| plugin_label(p)).collect();
        format!(" (+{} other installed: {})", labels.len(), labels.join(", "))
    };
    match (front::plugin_links_to(plugin, tc), marker) {
        (_, Some(_)) => {
            if let Some(foreign) = others.iter().find(|p| Marker::read(p).is_some_and(|m| m.foreign())) {
                Check::new(
                    Level::Warn,
                    WHAT,
                    format!("{path}, built for this rustc{extra}; {} is for another machine, nothing here loads it", foreign.display()),
                )
                .fix(foreign_remove_cmd(foreign))
            } else {
                Check::new(Level::Pass, WHAT, format!("{path}, built for this rustc{extra}"))
            }
        }
        (Some(_), None) => Check::new(Level::Warn, WHAT, format!("{path}, built for this rustc, has no marker{extra}")).fix("forge setup"),
        (None, None) => Check::new(Level::Warn, WHAT, format!("{path} does not say which rustc it was built for{extra}")).fix("forge setup"),
    }
}

fn store_check(resolved: &ResolvedStore, target: Option<&Path>) -> Check {
    const WHAT: &str = "store";
    let (path, source) = (resolved.path.display(), resolved.source.label());
    match Store::open(&resolved.path).and_then(|store| store.check_writable().map(|()| store)) {
        Ok(store) => {
            let st = store.status();
            let summary = format!("{path}: {} units, {} files ({}), reused {} times ({source})", st.units, st.blobs, human(st.blob_bytes), st.hits);
            if let Some(target) = target && store::link_mode() != store::LinkMode::Copy && store::different_filesystems(&resolved.path, target) {
                Check::new(Level::Warn, WHAT, format!("{summary}; store and {} are on different filesystems (reflinks disabled)", target.display()))
                    .fix("move the store onto the same filesystem: `forge store config set --project <path>` (or `forge store config set <path>`)")
            } else {
                Check::new(Level::Pass, WHAT, summary)
            }
        }
        Err(e) => Check::new(Level::Fail, WHAT, format!("cannot write to {path} ({source}): {e}"))
            .fix("fix its permissions, set FORGE_STORE, or run `forge store config set <path>`"),
    }
}

fn under_rosetta() -> bool {
    match std::env::var("__FORGE_ROSETTA").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => translated(),
    }
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
fn translated() -> bool {
    let mut translated: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: the name is NUL-terminated and `translated` is `len` bytes.
    let ok = unsafe {
        libc::sysctlbyname(c"sysctl.proc_translated".as_ptr(), (&raw mut translated).cast(), &mut len, std::ptr::null_mut(), 0)
    };
    ok == 0 && translated == 1
}

#[cfg(not(all(target_os = "macos", target_arch = "x86_64")))]
fn translated() -> bool {
    false
}

fn host(host: &str, plugin: &str, rosetta: bool) -> Check {
    const WHAT: &str = "host";
    if wrapper::is_linux_gnu_host(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: native Linux host, rustc loads {plugin}"))
    } else if rosetta {
        Check::new(Level::Warn, WHAT, format!("{host} under Rosetta: rustc loads {plugin}, translated and slower than native"))
            .fix("rustup set default-host aarch64-apple-darwin, reinstall the toolchains, then rebuild Forge and run `forge setup`")
    } else if wrapper::host_supported(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: rustc loads {plugin}"))
    } else {
        Check::new(Level::Fail, WHAT, format!("{host}: the Forge plugin does not run here, everything is compiled with LLVM"))
            .fix(format!("build on {}", wrapper::NATIVE_HOSTS.join(", ")))
    }
}

fn active_linker(host: &str, cc: Option<&Path>, resolved: &front::ResolvedLinker) -> Option<Check> {
    const WHAT: &str = "linker";
    let source_suffix = match resolved.source {
        front::LinkerSource::Default => String::new(),
        other => format!(" ({})", other.label()),
    };
    let finish = |desc: String| match &resolved.warning {
        Some(warn) => Check::new(Level::Warn, WHAT, desc).fix(warn.clone()),
        None => Check::new(Level::Pass, WHAT, desc),
    };
    if wrapper::is_linux_gnu_host(host) {
        let Some(cc) = cc else {
            return Some(
                Check::new(Level::Fail, WHAT, "no `cc` on PATH: rustc cannot link executables, build scripts or proc-macros")
                    .fix("install a C toolchain (Debian/Ubuntu: apt install gcc libc6-dev; Fedora: dnf install gcc)"),
            );
        };
        let mut desc = resolved.active_kind.to_string();
        if let Some(ver) = &resolved.version {
            desc.push_str(&format!(" ({ver})"));
        }
        if let Some(path) = &resolved.path {
            desc.push_str(&format!(" at {}", path.display()));
        }
        desc.push_str(&format!(" via {}{source_suffix}", cc.display()));
        return Some(finish(desc));
    }
    if host.ends_with("-pc-windows-msvc") && resolved.active_kind == "lld" {
        return Some(match &resolved.path {
            Some(path) => Check::new(Level::Pass, WHAT, format!("lld at {}{source_suffix}", path.display())),
            None => Check::new(
                Level::Warn,
                WHAT,
                format!("lld requested{source_suffix}, but bundled rust-lld was not found in sysroot; using link.exe"),
            ),
        });
    }
    if host.ends_with("-pc-windows-msvc") || host.ends_with("-apple-darwin") {
        return Some(finish(format!("{}{source_suffix}", resolved.active_kind)));
    }
    None
}

fn turbo_check(status: &front::TurboStatus, linker: &front::ResolvedLinker) -> Option<Check> {
    const WHAT: &str = "turbo";
    if let Some(warn) = &status.warning {
        return Some(Check::new(Level::Warn, WHAT, "off").fix(warn.clone()));
    }
    if !status.enabled {
        return None;
    }
    let tag = |explicit| if explicit { " [override]" } else { "" };
    let noop = match status.fast_noop {
        crate::noop_seal::Mode::Enforce => "1",
        crate::noop_seal::Mode::Shadow => "shadow",
        crate::noop_seal::Mode::Off => "0",
    };
    let linker_part = match linker.source {
        front::LinkerSource::Turbo => "FORGE_LINKER=auto".to_string(),
        other => format!("FORGE_LINKER={} [{}]", linker.active_kind, other.label()),
    };
    Some(Check::new(
        Level::Pass,
        WHAT,
        format!(
            "on (FORGE_FAST_NOOP={noop}{}, FORGE_CGU_CACHE={}{}, {linker_part})",
            tag(status.fast_noop_explicit),
            status.cgu_cache.as_str(),
            tag(status.cgu_cache_explicit),
        ),
    ))
}

fn windows(host: &str, enabled: bool) -> Option<Check> {
    const WHAT: &str = "windows";
    wrapper::is_experimental_windows(host).then(|| {
        if enabled {
            Check::new(Level::Pass, WHAT, "FORGE_EXPERIMENTAL_WINDOWS=1")
        } else {
            Check::new(Level::Fail, WHAT, format!("FORGE_EXPERIMENTAL_WINDOWS is not 1: everything for {host} is compiled with LLVM"))
                .fix(format!("{}: $env:FORGE_EXPERIMENTAL_WINDOWS = \"1\"", wrapper::WINDOWS_OPT_IN))
        }
    })
}

fn wasm_stds(sysroot: &Path) -> Vec<String> {
    let rustlib = sysroot.join("lib/rustlib");
    let mut found: Vec<String> = std::fs::read_dir(&rustlib)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|target| wrapper::is_wasm32(target) && rustlib.join(target).join("lib").is_dir())
        .collect();
    found.sort();
    found
}

fn wasip2(toolchain: Option<&str>, stds: &[String], wasmtime: Option<&Path>) -> Option<Check> {
    const WHAT: &str = "wasip2";
    const TARGET: &str = "wasm32-wasip2";
    let installed = stds.iter().any(|target| target == TARGET);
    Some(match (installed, wasmtime) {
        (true, Some(wasmtime)) => Check::new(Level::Pass, WHAT, format!("{TARGET} standard library installed; {} runs its components", wasmtime.display())),
        (true, None) => Check::new(
            Level::Warn,
            WHAT,
            format!("{TARGET} standard library installed, but no `wasmtime` on PATH: its components are built and cannot be run here (Node's WASI only runs wasm32-wasip1 modules)"),
        )
        .fix("install wasmtime (https://wasmtime.dev), or set `target.wasm32-wasip2.runner` in a cargo config"),
        (false, None) if stds.is_empty() => return None,
        (false, _) => {
            let seen = if !stds.is_empty() {
                format!("the toolchain has {}", stds.join(", "))
            } else {
                format!("`wasmtime` is {}", wasmtime.unwrap().display())
            };
            let tc = toolchain.map(|name| format!(" --toolchain {name}")).unwrap_or_default();
            Check::new(Level::Pass, WHAT, format!("no {TARGET} standard library ({seen}): `--target {TARGET}` does not build until it is installed"))
                .fix(format!("rustup target add{tc} {TARGET}"))
        }
    })
}

pub fn run_with_toolchain(explicit: Option<&str>, args: &[String]) -> i32 {
    if let [help] = args && (help == "-h" || help == "--help") {
        println!("usage: forge doctor");
        return 0;
    }
    if !args.is_empty() {
        eprintln!("usage: forge doctor");
        return 2;
    }
    let tc = front::find_toolchain(explicit);
    let plugins = front::find_plugins();
    let found = match &tc {
        Ok(tc) => front::find_plugin_for(tc),
        Err(_) => plugins.first().cloned(),
    };
    let others: Vec<PathBuf> = plugins.into_iter().filter(|p| found.as_ref() != Some(p)).collect();
    let marker = found.as_deref().and_then(Marker::read);
    let mut checks: Vec<Check> = forge_on_path().into_iter().collect();
    checks.push(host(HOST_TARGET, front::plugin_file_name(std::env::consts::OS), under_rosetta()));
    checks.push(toolchain(&tc, marker.as_ref(), explicit.is_some()));
    if let (Ok(tc), Ok(dir)) = (&tc, std::env::current_dir()) {
        checks.extend(project(tc, &dir));
    }
    if let Ok(tc) = &tc && std::env::var_os("FORGE_CARGO").is_none_or(|v| v.is_empty()) {
        checks.extend(cargo(tc.cargo(), &front::proxy("cargo"), &front::proxy("rustup")));
    }
    checks.push(plugin(&tc, found.as_deref(), marker.as_ref(), &others));
    checks.extend(windows(HOST_TARGET, wrapper::supported_target(HOST_TARGET)));
    let (rustc_ver, sysroot) = match &tc {
        Ok(tc) => (tc.version.as_str(), (!tc.sysroot().as_os_str().is_empty()).then(|| tc.sysroot())),
        Err(_) => ("", None),
    };
    let resolved_linker = front::describe_active_linker(HOST_TARGET, rustc_ver, sysroot);
    checks.extend(active_linker(HOST_TARGET, on_path("cc").as_deref(), &resolved_linker));
    checks.extend(turbo_check(&front::describe_turbo_status(), &resolved_linker));
    if let Ok(tc) = &tc {
        checks.extend(wasip2(tc.name().as_deref(), &wasm_stds(tc.sysroot()), on_path("wasmtime").as_deref()));
    }
    checks.extend(ccache());
    let cwd = std::env::current_dir().unwrap_or_default();
    checks.push(store_check(&Store::resolve_root(&cwd), Some(&front::project_target_dir(&cwd))));
    for check in &checks {
        let level = match check.level {
            Level::Pass => "pass",
            Level::Warn => "warn",
            Level::Fail => "FAIL",
        };
        println!("{level}  {}", check.to_string().replace('\n', "\n      "));
    }
    let count = |level| checks.iter().filter(|c| c.level == level).count();
    let (warned, failed) = (count(Level::Warn), count(Level::Fail));
    let s = if warned == 1 { "" } else { "s" };
    match failed {
        0 => println!("\nForge works ({warned} warning{s})."),
        _ => println!("\nForge is broken: {failed} failed, {warned} warning{s}."),
    }
    (failed > 0) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::fs;

    fn mk_linker(kind: &'static str, source: front::LinkerSource, ver: Option<&str>, path: Option<&str>, warn: Option<&str>) -> front::ResolvedLinker {
        front::ResolvedLinker { env_linker: None, env_no_lld: None, warning: warn.map(str::to_string), active_kind: kind, version: ver.map(str::to_string), path: path.map(PathBuf::from), source }
    }

    #[test]
    fn hints_display_cli_and_turbo_checks() {
        for ch in ["stable", "nightly"] { assert!(missing_plugin_fix(ch).starts_with("forge setup ") && missing_plugin_fix(ch).contains("downloads")); }
        for ch in ["dev", "nix"] { assert_eq!(missing_plugin_fix(ch), BUILD_PLUGIN); }
        assert_eq!(Check::new(Level::Pass, "store", "here").to_string(), "store      here");
        assert_eq!(Check::new(Level::Warn, "ccache", "no").fix("do").to_string(), "ccache     no\n           do");
        assert!(missing_plugin_found(false) == "not installed: everything is compiled with LLVM" && missing_plugin_found(true).contains("FORGE_HOME") && missing_plugin_found(true).contains("FORGE_STORE"));
        for (tc, arg, code) in [(None, "--help", 0), (None, "-h", 0), (Some("nightly-2026-11-13"), "--help", 0), (None, "--fix", 2), (Some("nightly-2026-11-13"), "--json", 2)] {
            assert_eq!(run_with_toolchain(tc, &[arg.to_string()]), code, "{arg}");
        }
        let turbo_l = mk_linker("lld", front::LinkerSource::Turbo, None, None, None);
        assert!(turbo_check(&front::resolve_turbo_status(None, None, None), &turbo_l).is_none());
        let on = turbo_check(&front::resolve_turbo_status(Some(OsStr::new("true")), None, None), &turbo_l).unwrap();
        assert_eq!((on.level, on.to_string()), (Level::Pass, "turbo      on (FORGE_FAST_NOOP=1, FORGE_CGU_CACHE=1, FORGE_LINKER=auto)".into()));
        let exp_l = front::ResolvedLinker { source: front::LinkerSource::EnvForgeLinker, ..turbo_l.clone() };
        let ov = turbo_check(&front::resolve_turbo_status(Some(OsStr::new("1")), Some(OsStr::new("0")), Some(OsStr::new("verify"))), &exp_l).unwrap();
        assert_eq!((ov.level, ov.to_string()), (Level::Pass, "turbo      on (FORGE_FAST_NOOP=0 [override], FORGE_CGU_CACHE=verify [override], FORGE_LINKER=lld [FORGE_LINKER])".into()));
        let bad = turbo_check(&front::resolve_turbo_status(Some(OsStr::new("bogus")), None, None), &turbo_l).unwrap();
        assert!(bad.level == Level::Warn && bad.to_string().contains("bogus") && bad.to_string().contains("FORGE_TURBO"));
    }

    #[test]
    fn host_windows_and_active_linker_checks() {
        for h in ["x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc"] {
            let off = windows(h, false).unwrap();
            assert!(off.level == Level::Fail && off.to_string().contains("FORGE_EXPERIMENTAL_WINDOWS=1") && windows(h, true).unwrap().level == Level::Pass);
        }
        assert!(windows("aarch64-apple-darwin", true).is_none() && windows("aarch64-apple-darwin", false).is_none());

        let sys = mk_linker("system", front::LinkerSource::Default, None, None, None);
        for linux in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let h = host(linux, "librustc_codegen_forge.so", false);
            let miss = active_linker(linux, None, &sys).unwrap();
            assert!(h.level == Level::Pass && h.to_string().contains("native Linux host") && h.to_string().contains(".so"));
            assert!(active_linker(linux, Some(Path::new("/usr/bin/cc")), &sys).unwrap().level == Level::Pass && miss.level == Level::Fail && miss.to_string().contains("apt install gcc") && windows(linux, false).is_none());
        }
        for mac in ["aarch64-apple-darwin", "x86_64-apple-darwin"] { assert_eq!(host(mac, "librustc_codegen_forge.dylib", false).level, Level::Pass); }
        let rosetta = host("x86_64-apple-darwin", "librustc_codegen_forge.dylib", true);
        assert!(rosetta.level == Level::Warn && rosetta.to_string().contains("rustup set default-host aarch64-apple-darwin"));
        for other in ["riscv64gc-unknown-linux-gnu", "aarch64-unknown-linux-musl"] {
            let h = host(other, "p", false);
            assert!(h.level == Level::Fail && h.to_string().contains("aarch64-unknown-linux-gnu") && active_linker(other, None, &sys).is_none());
        }

        let wild = mk_linker("wild", front::LinkerSource::EnvForgeLinker, Some("Wild version 0.4.0"), Some("/usr/local/bin/wild"), None);
        let c = active_linker("x86_64-unknown-linux-gnu", Some(Path::new("/usr/bin/cc")), &wild).unwrap();
        assert!(c.level == Level::Pass && ["wild", "Wild version 0.4.0", "/usr/local/bin/wild", "/usr/bin/cc", "FORGE_LINKER"].iter().all(|s| c.to_string().contains(s)));
        assert_eq!(active_linker("x86_64-unknown-linux-gnu", None, &wild).unwrap().level, Level::Fail);

        let warn_lld = mk_linker("lld", front::LinkerSource::EnvForgeLinker, None, Some("/sysroot/gcc-ld/ld.lld"), Some("FORGE_LINKER=wild requested, but `wild` was not found on PATH"));
        let wc = active_linker("x86_64-unknown-linux-gnu", Some(Path::new("/usr/bin/cc")), &warn_lld).unwrap();
        assert!(wc.level == Level::Warn && wc.to_string().contains("not found on PATH"));

        let win_lld = mk_linker("lld", front::LinkerSource::EnvForgeLinker, None, Some("C:/rustup/bin/rust-lld.exe"), None);
        let wl = active_linker("x86_64-pc-windows-msvc", None, &win_lld).unwrap();
        assert!(wl.level == Level::Pass && wl.to_string().contains("lld at C:/rustup/bin/rust-lld.exe"));
        assert_eq!(active_linker("x86_64-pc-windows-msvc", None, &front::ResolvedLinker { path: None, ..win_lld }).unwrap().level, Level::Warn);
        let mac_ld = active_linker("aarch64-apple-darwin", None, &mk_linker("ld-prime", front::LinkerSource::Default, None, None, None)).unwrap();
        assert!(mac_ld.level == Level::Pass && mac_ld.to_string().contains("ld-prime"));
    }

    #[test]
    fn wasip2_and_wasm_stds_checks() {
        let wt = Path::new("/usr/local/bin/wasmtime");
        assert!(wasip2(Some("nightly-2026-11-13"), &[], None).is_none() && wasip2(None, &[], None).is_none());
        let stds = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let cases: &[(Option<&str>, &[&str], Option<&Path>, Level, &str)] = &[
            (Some("nightly-2026-11-13"), &["wasm32-unknown-unknown", "wasm32-wasip2"], Some(wt), Level::Pass, "/usr/local/bin/wasmtime runs its components"),
            (Some("nightly-2026-11-13"), &["wasm32-wasip2"], None, Level::Warn, "install wasmtime (https://wasmtime.dev)"),
            (Some("nightly-2026-11-13"), &["wasm32-unknown-unknown", "wasm32-wasip1"], None, Level::Pass, "rustup target add --toolchain nightly-2026-11-13 wasm32-wasip2"),
            (None, &[], Some(wt), Level::Pass, "rustup target add wasm32-wasip2"),
            (None, &["wasm32-wasip3"], Some(wt), Level::Pass, "the toolchain has wasm32-wasip3"),
        ];
        for &(tc, list, runner, level, needle) in cases {
            let c = wasip2(tc, &stds(list), runner).unwrap();
            assert!(c.level == level && c.to_string().contains(needle), "{c}");
        }
        let dir = store::test_dir("doctor-wasm-stds");
        assert!(wasm_stds(&dir).is_empty());
        let rustlib = dir.join("lib/rustlib");
        for t in ["wasm32-wasip2", "wasm32-unknown-unknown", "aarch64-apple-darwin", "wasm64-unknown-unknown"] { fs::create_dir_all(rustlib.join(t).join("lib")).unwrap(); }
        fs::create_dir_all(rustlib.join("wasm32-wasip1")).unwrap();
        fs::write(rustlib.join("wasm32-wasip3"), "").unwrap();
        assert_eq!(wasm_stds(&dir), ["wasm32-unknown-unknown", "wasm32-wasip2"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_cargo_project_foreign_and_backend_checks() {
        let root = store::test_dir("store-probe");
        let (pid, tmp) = (std::process::id(), root.join(store::STORE_VERSION).join("tmp"));
        fs::create_dir_all(&tmp).unwrap();
        let mine = [root.join(format!("doctor-{pid}")), tmp.join(format!("doctor-{pid}")), tmp.join(format!("{pid}-0"))];
        for f in &mine { fs::write(f, "mine").unwrap(); }
        let resolved = ResolvedStore { path: root.clone(), source: store::StoreSource::Default };
        assert!(store_check(&resolved, None).level == Level::Pass && mine.iter().all(|f| fs::read_to_string(f).unwrap() == "mine") && fs::read_dir(&tmp).unwrap().count() == 2);
        fs::remove_dir_all(&tmp).unwrap();
        fs::write(&tmp, "").unwrap();
        assert_eq!(store_check(&resolved, None).level, Level::Fail);
        fs::remove_dir_all(root).unwrap();

        let dir = store::test_dir("doctor-misc");
        let (rustup, home_cargo, tc_cargo) = (dir.join("rustup"), dir.join("cargo"), dir.join("toolchain-cargo"));
        fs::write(&rustup, "rustup").unwrap();
        fs::write(&tc_cargo, "toolchain cargo").unwrap();
        assert!(cargo(&tc_cargo, &home_cargo, &rustup).is_none());
        fs::write(&home_cargo, "rustup").unwrap();
        assert!(cargo(&tc_cargo, &home_cargo, &rustup).is_none() && cargo(&tc_cargo, &tc_cargo, &rustup).is_none());
        fs::write(&home_cargo, "a cargo fork").unwrap();
        let cc = cargo(&tc_cargo, &home_cargo, &rustup).unwrap();
        assert!(cc.level == Level::Warn && cc.to_string().contains("FORGE_CARGO"));

        let inner = dir.join("proj/a/b");
        fs::create_dir_all(&inner).unwrap();
        fs::write(dir.join("proj/rust-toolchain.toml"), "[toolchain]\nchannel = \"1.90\"\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("proj/rust-toolchain.toml"), "1.90".into())));
        fs::write(dir.join("proj/a/rust-toolchain"), "nightly-2026-11-13\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("proj/a/rust-toolchain"), "nightly-2026-11-13".into())));

        let slot = dir.join("home/backend/nightly-x86_64");
        fs::create_dir_all(&slot).unwrap();
        let (slot_p, top_p, sib_p) = (slot.join(front::PLUGIN), dir.join("home/backend").join(front::PLUGIN), dir.join("bin").join(front::PLUGIN));
        fs::create_dir_all(sib_p.parent().unwrap()).unwrap();
        for p in [&slot_p, &top_p, &sib_p] { fs::write(p, "").unwrap(); }
        fs::write(front::version_marker(&top_p), "").unwrap();
        assert_eq!(foreign_remove_cmd(&slot_p), format!("rm -r {}", slot.display()));
        assert_eq!(foreign_remove_cmd(&top_p), format!("rm {} {}", top_p.display(), front::version_marker(&top_p).display()));
        assert_eq!(foreign_remove_cmd(&sib_p), format!("rm {}", sib_p.display()));

        let empty = dir.join("empty-backend");
        fs::create_dir_all(&empty).unwrap();
        let (dc, mc) = (missing_backend_check(&empty), missing_backend_check(&dir.join("no-such")));
        assert!(dc.level == Level::Fail && dc.to_string().contains(&format!("<toolchain>/{}", front::PLUGIN)) && dc.to_string().contains("unset it"));
        assert!(mc.level == Level::Fail && mc.to_string().contains("is not a file or backend directory"));
        fs::remove_dir_all(dir).unwrap();
    }
}
