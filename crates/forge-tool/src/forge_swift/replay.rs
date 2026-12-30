//! A local, bounded plan record. The lookup key covers the request, while
//! the seal also covers what only the driver knew (including its version,
//! the selected frontend and SDK). Store direct manifests publish by rename.

use std::ffi::OsString;
use std::path::Path;
use std::process::{Command, Stdio};
use std::{env, fs, io};

use super::{Build, Commands, HEADER_ENV, Plan, SWIFT_ENV, answer, program_digest, query};
use crate::hash::Hasher;
use crate::native_cache::{XCODE_SELECTORS, hash_metadata, xcode_sdk_identity};
use crate::store::Store;

const LIMIT: usize = 2 << 20;
const WMO_OBJECT: &str = "<swift-wmo-object>";
type Jobs = Vec<Vec<String>>;

pub(super) struct Cache {
    store: Store,
    key: String,
    output: Option<usize>,
}

fn stamp(h: &mut Hasher, path: &Path) -> Option<()> {
    h.field(path.as_os_str().as_encoded_bytes());
    match fs::symlink_metadata(path) {
        Ok(md) => {
            hash_metadata(h, &md);
            if md.is_symlink() {
                h.field(fs::read_link(path).ok()?.as_os_str().as_encoded_bytes());
                hash_metadata(h, &fs::metadata(path).ok()?);
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => h.field("absent"),
        Err(_) => return None,
    }
    Some(())
}

fn binary(h: &mut Hasher, path: &Path) -> Option<()> {
    stamp(h, path)?;
    h.field(path.canonicalize().ok()?.as_os_str().as_encoded_bytes());
    h.field(program_digest(path)?);
    Some(())
}

// A toolchain alias can resolve to a newly installed compiler. The driver
// can also inject options whose inputs are absent from the original argv.
pub(super) fn driver_override(get: impl Fn(&str) -> Option<OsString>) -> bool {
    const FLAGS: &[&str] = &["ADDITIONAL_SWIFT_DRIVER_FLAGS", "RC_DEBUG_OPTIONS", "RC_DEBUG_PREFIX_MAP", "RC_XBS", "RC_BASE_PROJECT_NAME"];
    get("TOOLCHAINS").is_some() || get(super::FRONTEND_ENV).is_some() || FLAGS.iter().any(|name| get(name).is_some_and(|v| !v.is_empty()))
}

// A build system can publish an object by renaming it out of a fresh
// directory on every build. Only the Apple driver, with the module name
// explicit and no other output, can share its plan across those directories.
fn output_argument(build: &Build<'_>, plan: &Plan) -> Option<usize> {
    let i = plan.named_wmo_output?;
    let path = Path::new(&build.args[i]);
    if !cfg!(target_os = "macos")
        || !path.is_absolute()
        || !build.args[i].ends_with(".o")
        || path.extension()? != "o"
        || !path.parent()?.is_dir()
        || path.is_dir()
    {
        return None;
    }
    let driver = build.swiftc.canonicalize().ok()?;
    (driver == Path::new("/usr/bin/swiftc") || driver.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend")).then_some(i)
}

fn driver_environment(h: &mut Hasher) -> Option<()> {
    let mut vars: Vec<_> = env::vars_os()
        .filter(|(k, _)| {
            k.to_str().is_some_and(|k| {
                SWIFT_ENV.contains(&k)
                    || HEADER_ENV.contains(&k)
                    || k.ends_with("_DEPLOYMENT_TARGET")
                    || ["SWIFT", "XCODE", "XCRUN", "xcrun", "DYLD_", "LD_", "CLANG_", "CCC_", "LC_"].iter().any(|prefix| k.starts_with(prefix))
                    || matches!(k, "PATH" | "HOME" | "LANG" | "TMPDIR" | "TOOLCHAIN_DIR" | "SDK_NAME" | "PLATFORM_NAME")
            })
        })
        .collect();
    vars.sort_unstable();
    h.field(vars.len().to_le_bytes());
    for (name, value) in vars {
        h.field(name.as_encoded_bytes());
        h.field(value.as_encoded_bytes());
    }
    if cfg!(target_os = "macos") {
        // libxcselect can select a different installation even with an
        // unchanged /usr/bin/swiftc. Include shadowed and absent selectors.
        for file in XCODE_SELECTORS.into_iter().chain([
            "/Applications/Xcode.app",
            "/Library/Developer/CommandLineTools/SDKs",
            "/usr/bin/xcrun",
            "/System/Library/CoreServices/SystemVersion.plist",
        ]) {
            let path = Path::new(file);
            stamp(h, path)?;
            if path.is_file() && file.contains("select") {
                h.field(fs::read(path).ok()?);
            }
        }
        if let Some(dir) = env::var_os("DEVELOPER_DIR") {
            stamp(h, Path::new(&dir))?;
        }
    }
    Some(())
}

#[cfg(target_os = "macos")]
pub(super) fn probe_key(real: &Path, flag: &str) -> Option<String> {
    let mut h = Hasher::derive_key("forge swiftpm compiler query v1");
    h.field(flag);
    for path in [real.to_owned(), real.with_file_name("swiftc"), real.with_file_name("swift-driver")] {
        stamp(&mut h, &path)?;
        h.field(path.canonicalize().ok()?.as_os_str().as_encoded_bytes());
    }
    driver_environment(&mut h)?;
    for var in ["TERM", "COLUMNS", "NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE"] {
        h.field(var);
        if let Some(value) = env::var_os(var) {
            h.field(value.as_encoded_bytes());
        }
    }
    if let Some(root) = env::var_os("SDKROOT") {
        xcode_sdk_identity(Path::new(&root), &mut h)?;
    }
    Some(h.hex())
}

fn request(build: &Build<'_>, plan: &Plan, output: Option<usize>) -> Option<String> {
    if plan.no_store.is_some() || driver_override(|name| env::var_os(name)) || build.args.iter().any(|a| a == "-Xclang-linker") {
        return None;
    }
    let mut h = Hasher::derive_key(if output.is_some() { "forge swiftc named WMO plan v1" } else { "forge swiftc driver plan v1" });
    h.field(env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    binary(&mut h, &build.swiftc)?;
    driver_environment(&mut h)?;
    // The driver can print the resolved SDK. Also track the original
    // selector in case it is retargeted while the old SDK stays installed.
    let roots = build.args.windows(2).filter(|a| a[0] == "-sdk").map(|a| Path::new(&a[1]));
    let sdkroot = env::var_os("SDKROOT");
    for root in roots.chain(sdkroot.iter().map(Path::new)) {
        stamp(&mut h, root)?;
        if root.is_dir() {
            xcode_sdk_identity(root, &mut h)?;
        }
    }
    h.field(build.args.len().to_le_bytes());
    for (i, arg) in build.args.iter().enumerate() {
        if output == Some(i) {
            h.field(Path::new(arg).file_name()?.as_encoded_bytes());
        } else {
            h.field(arg);
        }
    }
    h.field(plan.sources.len().to_le_bytes());
    for source in &plan.sources {
        h.field(source);
        // A prefix of simple imports is common. Keep it across body
        // edits. Bind the entire source for more complex imports, macros
        // and conditional compilation instead of trying to parse Swift.
        let text = fs::read_to_string(source).ok()?;
        let mut rest = text.as_str();
        while let Some((line, tail)) = rest.split_once('\n') {
            let line = line.trim();
            if !line.is_empty()
                && !line.strip_prefix("import ").is_some_and(|module| !module.is_empty() && module.chars().all(|c| c.is_alphanumeric() || c == '_'))
            {
                break;
            }
            rest = tail;
        }
        h.field(if rest.contains("import") || rest.contains('#') { &text } else { &text[..text.len() - rest.len()] });
    }
    Some(h.hex())
}

/// Re-evaluate the tools, SDK build, default SDK selection and plugins
/// named by the discovered jobs on every lookup, before executing any job.
pub(super) fn identity(commands: &Commands) -> Option<String> {
    identify(commands, binary)
}

/// A cheap snapshot bracketing the first compilation. This is only
/// a change detector. Published keys always use the full content hashes.
pub(super) fn snapshot(commands: &Commands) -> Option<String> {
    identify(commands, stamp)
}

fn identify(commands: &Commands, binary: fn(&mut Hasher, &Path) -> Option<()>) -> Option<String> {
    let mut h = Hasher::derive_key("forge swiftc resolved tools v1");
    let unit = commands.units.first()?;
    let frontend = Path::new(&unit.argv[0]);
    binary(&mut h, frontend)?;
    stamp(&mut h, frontend.parent()?)?;
    if unit.linux() {
        h.field("linux");
        if let Some(root) = unit.option("-sdk") {
            stamp(&mut h, Path::new(root))?;
        }
    } else {
        let sdk = Path::new(unit.option("-sdk")?);
        xcode_sdk_identity(sdk, &mut h)?;
        stamp(&mut h, sdk.parent()?)?;
        if let Some(platform) = sdk.ancestors().find(|p| p.extension().is_some_and(|ext| ext == "platform")) {
            stamp(&mut h, &platform.join("version.plist"))?;
            stamp(&mut h, &platform.join("Developer/SDKs/MacOSX.sdk"))?;
        }
    }
    h.field(unit.option("-target")?);
    for pair in unit.argv.windows(2) {
        match pair[0].as_str() {
            "-new-driver-path" | "-in-process-plugin-server-path" => binary(&mut h, Path::new(&pair[1]))?,
            "-external-plugin-path" | "-plugin-path" => {
                for part in pair[1].split('#') {
                    let path = Path::new(part);
                    stamp(&mut h, path)?;
                    if path.is_dir() {
                        let mut plugins = fs::read_dir(path).ok()?.map(|e| e.map(|e| e.path())).collect::<io::Result<Vec<_>>>().ok()?;
                        plugins.sort_unstable();
                        for plugin in plugins {
                            stamp(&mut h, &plugin)?;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(link) = &commands.link {
        binary(&mut h, Path::new(&link[0]))?;
    }
    Some(h.hex())
}

impl Cache {
    pub(super) fn new(build: &Build<'_>, plan: &Plan) -> Option<Self> {
        let output = output_argument(build, plan);
        Some(Self { key: request(build, plan, output)?, store: Store::open(&Store::default_root()).ok()?, output })
    }

    fn seal(&self, json: &str) -> String {
        let mut h = Hasher::derive_key("forge swiftc validated jobs v1");
        h.field(&self.key);
        h.field(json);
        h.hex()
    }

    pub(super) fn load(&self, build: &Build<'_>, plan: &Plan) -> Option<(Commands, String)> {
        let data = self.store.read_direct(&self.key, LIMIT)?;
        let (seal, json) = data.split_once('\n')?;
        if seal != self.seal(json) {
            return None;
        }
        let (version, tools, jobs): (String, String, Jobs) = serde_json::from_str(json).ok()?;
        let mut commands = Commands::validate(jobs, plan).ok()?;
        if let Some(i) = self.output {
            let [unit] = &mut commands.units[..] else { return None };
            if unit.planned != WMO_OBJECT || !unit.after.is_empty() {
                return None;
            }
            unit.planned.clone_from(&build.args[i]);
        }
        if identity(&commands)? != tools {
            return None;
        }
        // A launcher script can select a new compiler without itself
        // changing. Check its reported build too. For Xcode we fingerprint
        // the launcher, swift-driver and swift-frontend executables directly.
        if build.swiftc != Path::new("/usr/bin/swiftc")
            && build.swiftc.canonicalize().ok()? != Path::new(&commands.units[0].argv[0])
            && answer(query(Command::new(&build.swiftc).arg("--version"), Stdio::null()), "--version").ok()? != version
        {
            return None;
        }
        Some((commands, version))
    }

    pub(super) fn save(&self, build: &Build<'_>, plan: &Plan, commands: &Commands, version: &str, dir: &Path) -> Option<()> {
        // Without an SDK identity ask the driver for the current jobs on
        // every invocation. Individual objects can still be reused.
        if commands.autolink.is_some() || commands.units.first()?.linux() {
            return None;
        }
        commands.units.first()?.option("-sdk")?;
        if version.trim().is_empty() || request(build, plan, self.output)? != self.key {
            return None;
        }
        let mut jobs = Vec::new();
        for unit in &commands.units {
            let mut job = unit.argv.clone();
            let dest = if let Some(i) = self.output {
                if commands.units.len() != 1
                    || unit.planned != build.args[i]
                    || !unit.after.is_empty()
                    || unit.option("-module-name").is_none()
                    || job.iter().any(|arg| arg.contains(&unit.planned))
                {
                    return None;
                }
                WMO_OBJECT.to_string()
            } else {
                unit.planned.clone()
            };
            job.extend(["-o".into(), dest]);
            jobs.push(job);
            jobs.extend(unit.after.iter().cloned());
        }
        jobs.extend(commands.link.clone());
        let json = serde_json::to_string(&(version, identity(commands)?, jobs)).ok()?;
        if json.contains(dir.to_str()?) || json.len() + 65 > LIMIT {
            return None;
        }
        self.store.write_direct(&self.key, &format!("{}\n{json}", self.seal(&json))).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_overrides_prevent_plan_reuse() {
        let blocked = |name: &str, value: &str| driver_override(|key| (key == name).then(|| value.into()));
        assert!(blocked("TOOLCHAINS", "swift"));
        assert!(blocked("TOOLCHAINS", ""));
        for name in ["ADDITIONAL_SWIFT_DRIVER_FLAGS", "RC_DEBUG_OPTIONS", "RC_DEBUG_PREFIX_MAP", "RC_XBS", "RC_BASE_PROJECT_NAME"] {
            assert!(blocked(name, "1"), "{name}");
            assert!(!blocked(name, ""), "{name}");
        }
    }
}
