//! forge as the `swift-frontend` of a [`Mirror`]: what swiftc's driver runs for
//! every step of a plan that stays the driver's, and SwiftPM's too.
//!
//! Every command goes to the toolchain's frontend as it is, but one: the
//! optimized compilation of objects (`-frontend -c`). Its objects, and the
//! other files it writes (the module, its documentation, the dependencies,
//! the diagnostics...), come from the store, or from the frontend with, when
//! asked, Forge's code in the objects: the frontend then writes the LLVM IR in
//! their place, and everything else as it would.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write as _};
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::Arc;
use std::time::Instant;

use forge::ir::OptSize;
use forge::ir::c_payload::SourceLang;

use super::headers::{self, Stamp, stamp};
use super::mirror::{FRONTEND, Mirror, Settings};
#[cfg(test)]
use super::outputs::gnu_words;
use super::outputs::{FileMap, file_map, output_flag, output_kind, quoted, rename_targets, with_responses};
use super::{HEADER_ENV, compiler_roots, dependencies, is_object, linux_target};
use crate::hash::{self, Hasher};
use crate::ir_front_end::{
    ByIr, CHILDREN, Failure, Mode, Objects, Signals, caught_signal, compile_all, env_var, exit_code, guarded, output, refused, run as exec, salt, stopped, timeout,
    write_changed,
};
use crate::private_tmp::PrivateDir;
use crate::store::Store;

/// Says what is done on stderr, for a copy whose settings ask for no log.
pub(super) const EXPLAIN_ENV: &str = "__FORGE_SWIFT_EXPLAIN";
const NAMESPACE: &str = "swift-frontend-v1";
const OBJECTS: Objects =
    Objects { crate_name: "swift", output: "swift-module", made_by: "SWIFT_OBJECT_BY", compiler: "unknown", bad: "forge-swift-frontend-bad" };

/// Whether forge was run as the frontend of a toolchain.
pub(crate) fn stands_in(argv0: &OsStr) -> bool {
    #[cfg(target_os = "macos")]
    if super::probes::is_driver(Path::new(argv0)) {
        return true;
    }
    Path::new(argv0).file_name() == Some(OsStr::new(FRONTEND))
}

/// Runs a command of swiftc's driver.
pub(crate) fn run(argv0: &OsStr, args: Vec<OsString>) -> i32 {
    let Some((mirror, real)) = Mirror::of(Path::new(argv0)).and_then(|mirror| mirror.real().ok().map(|real| (mirror, real))) else {
        eprintln!("forge: {} is not a frontend `forge swift` made", argv0.to_string_lossy());
        return 127;
    };
    #[cfg(target_os = "macos")]
    if super::probes::is_driver(Path::new(argv0)) {
        return super::probes::run(&mirror, &real, &args);
    }
    let alone = || {
        let mut command = Command::new(&real);
        command.args(&args);
        exec(command)
    };
    let is = |n: usize, what: &str| args.get(n).is_some_and(|a| a == what);
    if !is(0, "-frontend") || !is(1, "-c") && !args.get(1).is_some_and(|a| a.as_encoded_bytes().starts_with(b"@")) {
        return alone();
    }
    let Some(given) = args.iter().map(|a| a.to_str().map(String::from)).collect::<Option<Vec<String>>>() else { return alone() };
    let Some(settings) = mirror.settings() else { return alone() };
    let env: Vec<(OsString, OsString)> = std::env::vars_os().collect();
    for (name, value) in &settings.env {
        if std::env::var_os(name).is_none() {
            // SAFETY: nothing else runs in this process yet.
            unsafe { std::env::set_var(name, value) };
        }
    }
    let module = given.iter().zip(&given[1..]).find(|(a, _)| *a == "-module-name").map(|(_, name)| format!("{name}: ")).unwrap_or_default();
    let shim = Shim { explain: settings.log || env_var(EXPLAIN_ENV).is_some(), mirror, real: real.clone(), settings, env };
    let mut order = match Order::read(given, &shim.settings) {
        Ok(order) => order,
        Err(None) => return alone(),
        Err(Some(why)) => {
            shim.say(format_args!("{module}swiftc compiles: {why}"));
            return alone();
        }
    };
    let end = shim.compile(&mut order);
    if let Some(status) = caught_signal() {
        return exit_code(status);
    }
    match end {
        End::Done => 0,
        End::Status(status) => exit_code(status),
        End::Alone => alone(),
    }
}

// -------------------------------------------------------- what is asked for

/// Options of the frontend that change nothing of what Forge does: the IR has
/// their effect, or they say how to write the other files.
const PLAIN: &[&str] = &[
    "-O",
    "-Osize",
    "-Ounchecked",
    "-enable-objc-interop",
    "-disable-objc-interop",
    "-stack-check",
    "-color-diagnostics",
    "-no-color-diagnostics",
    "-serialize-debugging-options",
    "-no-serialize-debugging-options",
    "-empty-abi-descriptor",
    "-validate-clang-modules-once",
    "-no-auto-bridging-header-chaining",
    "-auto-bridging-header-chaining",
    "-disable-clang-spi",
    "-enable-default-cmo",
    "-parse-as-library",
    "-enable-cross-import-overlays",
    "-disable-cross-import-overlays",
    "-index-system-modules",
    "-disable-cross-import-overlay-search",
    "-disable-implicit-swift-modules",
    "-enable-testing",
    "-enable-private-imports",
    "-enable-library-evolution",
    "-suppress-warnings",
    "-suppress-notes",
    "-suppress-remarks",
    "-warnings-as-errors",
    "-no-warnings-as-errors",
    "-application-extension",
    "-enable-bare-slash-regex",
    "-gnone",
    "-remove-runtime-asserts",
    "-disable-autolinking-runtime-compatibility",
    "-disable-autolinking-runtime-compatibility-concurrency",
    "-disable-autolinking-runtime-compatibility-dynamic-replacements",
    "-disable-autolink-frameworks",
    "-emit-clang-header-nonmodular-includes",
];
const PLAIN_PREFIXES: &[&str] = &["-strict-concurrency=", "-enforce-exclusivity=", "-clang-header-expose-decls=", "-strict-memory-safety"];

/// The same, for options followed by a value.
const WITH_VALUE: &[&str] = &[
    "-module-name", "-target", "-target-cpu", "-sdk", "-module-cache-path", "-prebuilt-module-cache-path", "-swift-version", "-language-mode", "-D",
    "-package-name", "-load-resolved-plugin", "-load-plugin-executable", "-load-plugin-library", "-in-process-plugin-server-path", "-file-compilation-dir",
    "-const-gather-protocols-file", "-const-gather-protocols-list", "-clang-target", "-target-sdk-version", "-target-sdk-name", "-num-threads",
    "-index-unit-output-path", "-resource-dir", "-module-link-name", "-enable-upcoming-feature", "-new-driver-path", "-entry-point-function-name",
    "-user-module-version", "-autolink-library", "-disable-autolink-library", "-disable-autolink-framework", "-debug-prefix-map", "-file-prefix-map",
    "-runtime-compatibility-version", "-default-isolation", "-module-alias", "-module-abi-name", "-emit-clang-header-min-access", "-Wwarning", "-Werror",
];

/// The same, for options followed by several values: what swiftc's driver found
/// out of the modules there are.
const WITH_VALUES: &[(&str, usize)] = &[("-module-can-import", 1), ("-module-can-import-version", 3), ("-swift-module-cross-import", 2)];

/// Where the compiler looks for modules and headers.
const SEARCH: &[&str] = &["-I", "-Isystem", "-F", "-Fsystem"];
/// Experimental features that change nothing of the code.
const FEATURES: &[&str] = &["DebugDescriptionMacro"];
/// A bridging header, or what swiftc made of one.
const BRIDGING: &[&str] =
    &["-import-objc-header", "-import-bridging-header", "-internal-import-bridging-header", "-import-pch", "-internal-import-pch", "-bridging-header-pch-key"];
/// The name of the dependency file Forge asks for itself.
const OWN_DEPS: &str = "own.d";

/// A command that compiles objects.
#[derive(Debug, Default)]
struct Order {
    // Keep the module directory live through both compilation and fallback,
    // including failures after the cache path has been added to the order.
    module_lease: Option<fs::File>,
    /// Only code generation options, for the native backend on optimized IR.
    backend: Vec<String>,
    /// SwiftPM's default debug flag, never a Clang value or a user request.
    implicit_debug: Option<usize>,
    /// The command, with the response files it names read.
    args: Vec<String>,
    /// Whether it had any: a command this long needs one.
    response: bool,
    /// What of it goes into a key: the files that list others, which the
    /// driver names anew each time, are there with their contents.
    key: Vec<String>,
    /// The objects, in the order of the modules the frontend makes.
    objects: Vec<String>,
    /// Where in `args` they are, or the file that lists them.
    object_args: Vec<usize>,
    /// The indexer would otherwise name its units after the temporary IR.
    index_objects: bool,
    /// The other files it writes.
    others: Vec<String>,
    /// Destinations given directly, outside the supplementary map.
    other_args: Vec<usize>,
    /// Where in `args` the file that lists them is, if one does, and what it
    /// says: a source, then the kind and the name of each file.
    map: Option<(usize, FileMap)>,
    /// Those of them that say which files it read.
    dependencies: Vec<String>,
    /// Whether it is asked for none, and can be asked for one ([`OWN_DEPS`]).
    ask_dependencies: bool,
    /// The files its arguments name, or may.
    names: Vec<PathBuf>,
    /// Those of them the map of the modules names, which have to be there.
    mapped: Vec<PathBuf>,
    /// The compiled Clang modules among these, each with its module map.
    clang_modules: Vec<(PathBuf, PathBuf)>,
    /// Whether the modules are the ones the command names, and no directory is
    /// searched for them.
    explicit: bool,
    /// The directories of macros it names.
    plugins: Vec<PathBuf>,
    /// Implicit Swift and Clang search paths, checked before and after compilation.
    search: Vec<PathBuf>,
    /// The maps of `-fmodule-map-file=`, whose headers the arguments do not name.
    module_maps: Vec<PathBuf>,
    /// The directories of the headers of a Linux host, when it is the sysroot.
    host: Vec<PathBuf>,
    sdk: Option<String>,
    clang_sysroot: Option<PathBuf>,
    resources: Option<String>,
    target: String,
    module: String,
    level: (u8, OptSize),
    jobs: usize,
    no_forge: Option<String>,
    no_store: Option<String>,
}

impl Order {
    /// Reads the command, or says why the frontend runs it alone (`None`: it
    /// is not optimized, which needs no words).
    fn read(given: Vec<String>, settings: &Settings) -> Result<Order, Option<String>> {
        Self::read_in(given, settings, &std::env::temp_dir())
    }

    fn read_in(given: Vec<String>, settings: &Settings, temp: &Path) -> Result<Order, Option<String>> {
        let mut order = Order { jobs: 1, ..Order::default() };
        let mut object_keys = Vec::new();
        let mut explicit_index = false;
        order.response = given.iter().any(|a| a.starts_with('@'));
        order.args = with_responses(given)?;
        if order.args.get(1).is_none_or(|a| a != "-c") || !order.args.iter().any(|a| matches!(a.as_str(), "-O" | "-Osize" | "-Ounchecked")) {
            return Err(None);
        }
        let read = |path: &str| super::outputs::read_list(path).map_err(|e| format!("{path}: {e}"));
        let args = std::mem::take(&mut order.args);
        let explicit = ["-disable-implicit-swift-modules", "-explicit-swift-module-map-file", "-fno-implicit-modules", "-fno-implicit-module-maps"]
            .iter()
            .all(|want| args.iter().any(|a| a == want));
        order.explicit = explicit;
        let (mut inputs, mut primaries, mut i) = (0, Vec::new(), 2);
        order.key.extend(args[..2].iter().cloned());
        while let Some(arg) = args.get(i) {
            i += 1;
            let a = arg.as_str();
            if !a.starts_with('-') {
                if !a.ends_with(".swift") {
                    return Err(Some(format!("{a} is no .swift file")));
                }
                inputs += 1;
                order.names.push(a.into());
                order.key.push(arg.clone());
                continue;
            }
            order.key.push(arg.clone());
            if PLAIN.contains(&a) || PLAIN_PREFIXES.iter().any(|p| a.starts_with(p)) {
                if matches!(a, "-O" | "-Osize" | "-Ounchecked" | "-enable-objc-interop" | "-disable-objc-interop" | "-stack-check") {
                    order.backend.push(arg.clone());
                }
                match a {
                    "-O" | "-Ounchecked" => order.level = (3, OptSize::None),
                    "-Osize" => order.level = (2, OptSize::Size),
                    _ => {}
                }
                continue;
            }
            if ["-g", "-gline-tables-only", "-gdwarf-types"].contains(&a) {
                if a == "-g" && settings.line_tables {
                    order.implicit_debug = Some(i - 1);
                } else {
                    order.no_forge.get_or_insert_with(|| format!("the debug information swiftc writes ({a})"));
                }
                continue;
            }
            if a == "-debug-info-format=dwarf" || a.starts_with("-dwarf-version=") {
                continue;
            }
            if let Some((_, n)) = WITH_VALUES.iter().find(|(name, _)| *name == a) {
                order.key.extend(args.iter().skip(i).take(*n).cloned());
                i += n;
                continue;
            }
            // All others have a value.
            let at = i;
            let Some(value) = args.get(at) else { return Err(Some(format!("Forge does not know {a}"))) };
            i += 1;
            if matches!(a, "-target" | "-module-name" | "-target-cpu" | "-sdk" | "-resource-dir" | "-Xllvm") {
                order.backend.extend([arg.clone(), value.clone()]);
            }
            let mut in_key = Some(value.clone());
            match a {
                "-o" => {
                    order.objects.push(value.clone());
                    order.object_args.push(at);
                    object_keys.push(order.key.len());
                }
                "-output-filelist" => {
                    let list = read(value)?;
                    order.objects.extend(list.lines().map(String::from));
                    order.object_args.push(at);
                    object_keys.push(order.key.len());
                    in_key = Some(list);
                }
                "-filelist" => {
                    let list = read(value)?;
                    if let Some(other) = list.lines().find(|f| !f.ends_with(".swift")) {
                        return Err(Some(format!("{other} is no .swift file")));
                    }
                    inputs += list.lines().count();
                    order.names.extend(list.lines().map(PathBuf::from));
                    in_key = Some(list);
                }
                "-primary-filelist" => {
                    let list = read(value)?;
                    primaries.extend(list.lines().map(String::from));
                    order.names.extend(list.lines().map(PathBuf::from));
                    in_key = Some(list);
                }
                "-primary-file" if value.ends_with(".swift") => {
                    inputs += 1;
                    primaries.push(value.clone());
                    order.names.push(value.into());
                }
                "-supplementary-output-file-map" => {
                    let map = read(value)?;
                    if order.map.is_some() {
                        return Err(Some("several supplementary output maps".into()));
                    }
                    let parsed = order.supplementary(&map)?;
                    in_key = Some(serde_json::to_string(&parsed).map_err(|e| e.to_string())?);
                    order.map = Some((at, parsed));
                }
                "-explicit-swift-module-map-file" => {
                    let map = read(value)?;
                    let map: serde_json::Value = serde_json::from_str(&map).map_err(|e| format!("{value}: {e}"))?;
                    paths_of(&map, false, &mut order.mapped);
                    order.names.extend_from_slice(&order.mapped);
                    let path = |module: &serde_json::Value, name: &str| Some(PathBuf::from(module.get(name)?.as_str()?));
                    let modules = map.as_array().into_iter().flatten();
                    order.clang_modules.extend(modules.filter_map(|m| Some((path(m, "clangModulePath")?, path(m, "clangModuleMapPath")?))));
                    in_key = Some(map.to_string());
                }
                "-Xllvm" if value == "-aarch64-use-tbi" => {}
                "-Xllvm" => {
                    order.no_forge.get_or_insert_with(|| format!("an option of LLVM's ({value})"));
                }
                "-enable-experimental-feature" if FEATURES.contains(&value.as_str()) => {}
                "-enable-experimental-feature" => {
                    order.no_forge.get_or_insert_with(|| format!("an experimental feature ({value})"));
                }
                "-index-store-path" => {
                    order.index_objects = true;
                    order.no_store.get_or_insert_with(|| "it also writes an index".into());
                }
                // Only its time counts, to check modules again.
                "-clang-build-session-file" => {}
                // The name of the module for a debugger, which may be one of
                // the files this command writes.
                "-debug-module-path" => {}
                "-Xcc" => {
                    let color = matches!(value.as_str(), "-fcolor-diagnostics" | "-fno-color-diagnostics");
                    // The SDK's, with the times of its files.
                    let sdk_cache = at >= 3 && args[at - 2] == "-ivfsstatcache";
                    let tracked = !explicit && order.implicit_cc(value, &args, at);
                    if !explicit && !color && !tracked || gives_text(value) || super::untracked_definition(value) {
                        order.no_store.get_or_insert_with(|| format!("-Xcc {value} can give the compiler files that are not in the key"));
                    } else if !sdk_cache {
                        order.names.extend(files_in(value));
                    }
                }
                "-plugin-path" | "-external-plugin-path" => order.plugins.push(value.split('#').next().unwrap_or("").into()),
                _ if SEARCH.contains(&a) => {
                    let tracked = a == "-I" && linux_target(&order.target) || matches!(a, "-I" | "-F") && order.target.contains("-apple-macos");
                    if !explicit && tracked && Path::new(value).is_absolute() {
                        order.search.push(value.into());
                    } else if !explicit {
                        order.no_store.get_or_insert_with(|| format!("{a} gives the compiler files that are not in the key"));
                    }
                }
                _ if BRIDGING.contains(&a) => {
                    order.no_store.get_or_insert_with(|| "a bridging header reads files that are not in the key".into());
                }
                _ if output_flag(a) => {
                    order.other_args.push(at);
                    order.others.push(value.clone());
                }
                _ if WITH_VALUE.contains(&a) => {
                    match a {
                        "-index-unit-output-path" => explicit_index = true,
                        "-sdk" => order.sdk = Some(value.clone()),
                        "-resource-dir" => order.resources = Some(value.clone()),
                        "-target" => order.target = value.clone(),
                        "-module-name" => order.module = value.clone(),
                        "-num-threads" => order.jobs = value.parse::<usize>().map_err(|_| format!("-num-threads {value}"))?.clamp(1, CHILDREN),
                        _ => {}
                    }
                    order.names.extend(files_in(value));
                }
                _ => return Err(Some(format!("Forge does not know {a}"))),
            }
            if a == "-emit-dependencies-path" {
                order.dependencies.push(value.clone());
            }
            order.key.extend(in_key);
        }
        if inputs == 0 || order.objects.is_empty() {
            return Err(Some("it names no object or no .swift file".into()));
        }
        if let Some(other) = order.objects.iter().chain(&order.others).find(|o| *o == "-" || o.starts_with("/dev/")) {
            return Err(Some(format!("an output that is no file ({other})")));
        }
        if order.object_args.len() > 1 && order.object_args.iter().any(|&at| args[at - 1] == "-output-filelist") {
            return Err(Some("several lists of objects".into()));
        }
        // Some drivers repeat the primary object destinations in the
        // supplementary map. They must match the ordered primary list.
        if let Some((_, map)) = &order.map {
            for (source, row) in map {
                if let Some(object) = row.get("object") {
                    let at = primaries.iter().position(|p| p == source).or_else(|| {
                        (primaries.is_empty() && order.objects.len() == 1 && order.names.contains(&PathBuf::from(source))).then_some(0)
                    });
                    if at.and_then(|i| order.objects.get(i)) != Some(object) {
                        return Err(Some(format!("conflicting object for {source} in the supplementary map")));
                    }
                }
            }
        }
        // There is one for each primary file, or one for the module.
        order.ask_dependencies = order.dependencies.is_empty() && primaries.len() <= 1 && order.map.as_ref().is_none_or(|(_, map)| map.len() == 1);
        if order.dependencies.is_empty() && !order.ask_dependencies {
            order.no_store.get_or_insert_with(|| "the frontend is not asked which files it reads".into());
        }
        if !order.target.contains("-apple-macos") && !linux_target(&order.target) {
            order.no_forge.get_or_insert_with(|| format!("unsupported Swift target {}", order.target));
        }
        if order.names.iter().any(|name| name.extension().is_some_and(|ext| ext == "swift") && super::outputs::special(name)) {
            return Err(Some("a non-regular source".into()));
        }
        if order.objects.iter().chain(&order.others).any(super::outputs::special) {
            return Err(Some("a non-regular output".into()));
        }
        order.index_objects &= !explicit_index;
        order.args = args;
        if linux_target(&order.target) {
            order.host = headers::host(false);
        }
        if settings.driver_link {
            order.key_temporary_objects(temp, &object_keys);
        }
        Ok(order)
    }

    /// The driver chooses a fresh directory for each link. An object-only
    /// job with no supplementary outputs can reuse the same bytes there.
    /// Keep the names and their order. Only the key loses the random path.
    fn key_temporary_objects(&mut self, temp: &Path, positions: &[usize]) {
        if self.no_forge.is_some() || self.implicit_debug.is_some() || !self.others.is_empty() {
            return;
        }
        let Some(dir) = self.objects.first().and_then(|path| Path::new(path).parent()) else { return };
        if let Some((at, map)) = &self.map
            && (Path::new(&self.args[*at]).parent() != Some(dir) || !map.values().all(BTreeMap::is_empty))
        {
            return;
        }
        let Some(id) = dir.file_name().and_then(OsStr::to_str).and_then(|name| name.strip_prefix("TemporaryDirectory.")) else { return };
        if dir.parent() != Some(temp) || id.len() != 6 || !id.bytes().all(|c| c.is_ascii_alphanumeric()) {
            return;
        }
        let mut names = Vec::new();
        for object in &self.objects {
            let path = Path::new(object);
            if path.parent() != Some(dir) || path.extension() != Some(OsStr::new("o")) {
                return;
            }
            let Some(name) = path.file_name().and_then(OsStr::to_str) else { return };
            names.push(name);
        }
        // An embedded NUL cannot collide with a literal output argument.
        if let [at] = positions {
            self.key[*at] = format!("\0{}", names.join("\0"));
        } else if positions.len() == names.len() {
            for (&at, name) in positions.iter().zip(names) {
                self.key[at] = format!("\0{name}");
            }
        }
    }

    /// SwiftPM can leave its imports implicit. Only accept known options
    /// with absolute search paths. The ordinary file key covers module maps.
    fn implicit_cc(&mut self, value: &str, args: &[String], at: usize) -> bool {
        let apple = self.target.contains("-apple-macos");
        if !apple && !linux_target(&self.target) {
            return false;
        }
        let accepts = |flag: &str, dir: &str| {
            match flag {
                "-I" => Path::new(dir).is_absolute(),
                "-F" => apple && Path::new(dir).is_absolute(),
                "-isysroot" => apple && self.sdk.as_deref() == Some(dir),
                // A Linux package may pass its SDK to Clang alone.
                "--sysroot" => {
                    !apple
                        && Path::new(dir).is_absolute()
                        && self.clang_sysroot.is_none()
                        && self.resources.as_deref().map(Path::new).is_some_and(|p| p == Path::new(dir).join("usr/lib/swift"))
                }
                _ => false,
            }
        };
        if args.get(at + 1).is_some_and(|s| s == "-Xcc") && args.get(at + 2).is_some_and(|dir| accepts(value, dir)) {
            return true;
        }
        if at >= 3 && args[at - 3] == "-Xcc" && accepts(&args[at - 2], value) {
            match args[at - 2].as_str() {
                "-I" | "-F" => self.search.push(value.into()),
                "--sysroot" => self.clang_sysroot = Some(value.into()),
                _ => {}
            }
            return true;
        }
        if matches!(value, "-fPIC" | "-g") {
            return true;
        }
        if let Some(dir) = value.strip_prefix("-I").filter(|dir| Path::new(dir).is_absolute()) {
            self.search.push(dir.into());
            return true;
        }
        if value == "-working-directory" {
            return args.get(at + 1).is_some_and(|s| s == "-Xcc") && args.get(at + 2).is_some_and(|dir| Path::new(dir).is_absolute());
        }
        if at >= 3 && args[at - 2] == "-working-directory" && Path::new(value).is_absolute() {
            return true;
        }
        if let Some(map) = value.strip_prefix("-fmodule-map-file=").map(Path::new).filter(|map| map.is_absolute()) {
            self.module_maps.push(map.into());
            return true;
        }
        value == "-fno-omit-frame-pointer"
            || value.starts_with("-D")
            || value.starts_with("-fmodules-prune-interval=")
            || value.starts_with("-fmodules-prune-after=")
    }

    /// Reads the map of the files the frontend writes next to the objects.
    fn supplementary(&mut self, map: &str) -> Result<FileMap, String> {
        let name = "-supplementary-output-file-map";
        let map = file_map(map)?;
        for (kind, path) in map.values().flatten() {
            if kind == "object" {
                continue; // Validated against -o or -output-filelist once both are known.
            }
            if output_kind(kind).is_none() {
                return Err(format!("Forge does not know the {kind} of {name}"));
            }
            if kind == "dependencies" {
                self.dependencies.push(path.clone());
            }
            self.others.push(path.clone());
        }
        Ok(map)
    }

    /// Keep the public names for the key, dependency targets and publication.
    /// Only the command and the dependency files we read use private paths.
    fn stage(&mut self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        let text = |p: &Path| p.to_str().map(String::from).ok_or_else(|| io::Error::other("a path that is not UTF-8"));
        let mut paths = Vec::new();
        let mut names = BTreeMap::new();
        for (i, name) in self.objects.iter().chain(&self.others).enumerate() {
            let base = Path::new(name).file_name().ok_or_else(|| io::Error::other("missing output name"))?;
            let parent = dir.join(format!("out-{i}"));
            fs::create_dir(&parent)?;
            let path = parent.join(base);
            if names.insert(name, text(&path)?).is_some() {
                return Err(io::Error::other("repeated output"));
            }
            paths.push(path);
        }
        for &at in self.object_args.iter().chain(&self.other_args) {
            if self.args[at - 1] == "-output-filelist" {
                let list = dir.join("native-objects");
                fs::write(&list, self.objects.iter().map(|name| format!("{}\n", names[name])).collect::<String>())?;
                self.args[at] = text(&list)?;
            } else {
                self.args[at] = names[&self.args[at]].clone();
            }
        }
        if let Some((_, map)) = &mut self.map {
            for path in map.values_mut().flat_map(|row| row.values_mut()) {
                *path = names[&*path].clone();
            }
        }
        for path in &mut self.dependencies {
            *path = names[&*path].clone();
        }
        if self.index_objects {
            for object in &self.objects {
                self.args.extend(["-index-unit-output-path".into(), object.clone()]);
            }
        }
        Ok(paths)
    }

    fn ir_files(&self, dir: &Path) -> Vec<PathBuf> {
        (0..self.objects.len()).map(|n| dir.join(format!("{n}.ll"))).collect()
    }

    /// Take all the bytes of this invocation before publishing any of them.
    /// A native retry supplies only the objects Forge did not finish, and
    /// its own supplementary files. Never read a public destination here.
    fn capture(&self, dir: &Path, mut paths: Vec<PathBuf>, made: Option<Made>) -> io::Result<Vec<Vec<u8>>> {
        if made.as_ref().is_some_and(Made::complete) {
            paths[..self.objects.len()].clone_from_slice(&self.ir_files(dir));
        }
        if !self.dependencies.is_empty() {
            let public: Vec<_> = self.objects.iter().chain(&self.others).cloned().collect();
            for file in &self.dependencies {
                rename_targets(Path::new(file), &paths, &public)?;
            }
        }
        let mut objects = made.map(|m| m.objects).unwrap_or_default().into_iter();
        paths.into_iter().enumerate().map(|(i, path)| {
            let bytes = match objects.next().flatten() {
                Some(object) => object,
                None => fs::read(path)?,
            };
            if i < self.objects.len() {
                is_object(&bytes).map_err(io::Error::other)?;
            }
            Ok(bytes)
        }).collect()
    }

    /// Avoid repeatedly growing large SIL callers before the backend
    /// sees the module. Leave primary files and explicit optimization,
    /// debugging and toolchain choices alone. The original command stays
    /// available if the selected frontend cannot emit IR with the limit.
    fn ir_command(&self, real: &Path, ir: &[PathBuf], dir: &Path) -> io::Result<Vec<String>> {
        let mut args = self.command(Some(ir), dir)?;
        let apple = self.target.starts_with("arm64-apple-macos") && real.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend");
        let linux = self.target.starts_with("aarch64-")
            && linux_target(&self.target)
            && real.ends_with("bin/swift-frontend")
            && super::swift_prefix(real).is_some_and(|p| p.join("lib/swift/linux").is_dir());
        if linux && let Some(at) = self.implicit_debug {
            args[at] = "-gline-tables-only".into();
        }
        if self.implicit_debug.is_some()
            && self.no_forge.is_none()
            && self.objects.len() > 1
            && (apple || linux)
            && !self.args.iter().any(|a| matches!(a.as_str(), "-primary-file" | "-primary-filelist" | "-Osize" | "-Ounchecked"))
        {
            args.extend(["-Xllvm".into(), "-sil-inline-overall-caller-block-limit=128".into()]);
            if apple {
                // Let Swift merge short witness accessors before lowering.
                // Its pass keeps the metadata and the cache slot distinct
                // for each conformance and passes both to the shared body.
                args.extend(["-Xllvm".into(), "-swiftmergefunc-threshold=8".into()]);
            }
        }
        Ok(args)
    }

    /// The same command, with its own files in `dir`: for the LLVM IR, the
    /// modules `ir` in place of the objects.
    fn command(&self, ir: Option<&[PathBuf]>, dir: &Path) -> io::Result<Vec<String>> {
        let text = |path: &Path| path.to_str().map(String::from).ok_or_else(|| io::Error::other("a path that is not UTF-8"));
        let mut args = self.args.clone();
        if let Some(ir) = ir {
            args[1] = "-emit-ir".into();
            // The object writer emits only line tables. Avoid serializing
            // thousands of unused type and variable records into the IR.
            if let Some(at) = self.implicit_debug
                && self.target.contains("-apple-macos")
            {
                args[at] = "-gline-tables-only".into();
            }
            let names = ir.iter().map(|path| text(path)).collect::<io::Result<Vec<_>>>()?;
            match self.object_args[..] {
                [at] if args[at - 1] == "-output-filelist" => {
                    let list = dir.join("objects");
                    fs::write(&list, names.iter().map(|n| format!("{n}\n")).collect::<String>())?;
                    args[at] = text(&list)?;
                }
                _ => {
                    for (&at, name) in self.object_args.iter().zip(names) {
                        args[at] = name;
                    }
                }
            }
        }
        match (self.ask_dependencies, &self.map) {
            (false, None) => {}
            (true, None) => args.extend(["-emit-dependencies-path".into(), text(&dir.join(OWN_DEPS))?]),
            (ask, Some((at, map))) => {
                let (mut map, file) = (map.clone(), dir.join("outputs"));
                for files in map.values_mut() {
                    if ir.is_some() {
                        // -o / -output-filelist now names the private IR.
                        files.remove("object");
                    }
                    if ask {
                        files.insert("dependencies".into(), text(&dir.join(OWN_DEPS))?);
                    }
                }
                fs::write(&file, serde_json::to_vec_pretty(&map)?)?;
                args[*at] = text(&file)?;
            }
        }
        if !self.response {
            return Ok(args);
        }
        let file = dir.join("arguments");
        fs::write(&file, args[1..].iter().map(|a| quoted(a)).collect::<String>())?;
        Ok(vec![args[0].clone(), format!("@{}", text(&file)?)])
    }

    /// The files of an entry of the store, by their names in it.
    fn outputs(&self, by: &str) -> Vec<(String, PathBuf)> {
        let named = |kind: &str, files: &[String]| files.iter().enumerate().map(|(n, file)| (format!("{kind}-{n}"), file.into())).collect::<Vec<_>>();
        let mut outputs = named(&format!("object-{by}"), &self.objects);
        outputs.extend(named("other", &self.others));
        outputs
    }
}

/// The files an option's value can name: all of it, what follows each `=`
/// (`-fmodule-file=NAME=PATH`), the parts between `#`.
fn files_in(value: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = value.split('#').map(PathBuf::from).collect();
    files.extend(value.match_indices('=').map(|(at, _)| PathBuf::from(&value[at + 1..])));
    files.push(value.into());
    files
}

/// Whether an option of Clang's has it read a header, or a file of options, on
/// its own: what that includes is in no compiled module, and in no key.
/// (`-include FILE`, `-includeFILE`, `-include-pch FILE`, `-Wp,-imacros,FILE`...)
fn gives_text(option: &str) -> bool {
    const READ: &[&str] = &["-include", "--include", "-imacros", "--imacros", "--config", "@"];
    option.split(',').any(|part| READ.iter().any(|read| part.starts_with(read)))
}

/// The paths in the map of the modules: what starts with `/`, and what a field
/// named for one has (`is_path`), which the frontend looks for from its working
/// directory when it is relative.
fn paths_of(json: &serde_json::Value, is_path: bool, paths: &mut Vec<PathBuf>) {
    match json {
        serde_json::Value::String(s) if s.starts_with('/') || is_path && !s.is_empty() => paths.push(s.into()),
        serde_json::Value::Array(values) => values.iter().for_each(|v| paths_of(v, is_path, paths)),
        serde_json::Value::Object(fields) => {
            fields.iter().for_each(|(name, v)| paths_of(v, name.ends_with("Path") || name.ends_with("Paths"), paths));
        }
        _ => {}
    }
}

/// Whether the compiled Clang module `pcm` was made from the header `name`, as
/// the module calls it. Its list of the files it was made from has their names
/// as blobs of LLVM's bitstream, which start on 4 bytes.
fn made_from(pcm: &[u8], name: &[u8]) -> bool {
    // (`a.h` is neither `a.hpp` nor `sub/a.h`.)
    let longer = |rest: &[u8]| [&b"h"[..], b"pp", b"xx", b"++", b"p\0"].iter().any(|more| rest.starts_with(more));
    let is_name = |at: usize| at.is_multiple_of(4) && !pcm[..at].ends_with(b"/") && !longer(&pcm[at + name.len()..]);
    !name.is_empty() && memchr::memmem::find_iter(pcm, name).any(is_name)
}

/// The names a Clang module with the map `map` can have for the file `path`: a
/// file below the directory of the module is called from there. (The map of a
/// framework is in its `Modules`.)
fn names_in_module<'a>(path: &'a Path, map: &Path) -> Vec<&'a [u8]> {
    let mut names = vec![path.as_os_str().as_encoded_bytes()];
    names.extend(map.ancestors().skip(1).take(2).filter_map(|dir| Some(path.strip_prefix(dir).ok()?.as_os_str().as_encoded_bytes())));
    names
}

// -------------------------------------------------------------------- keys

struct SearchInputs {
    pasted: BTreeSet<PathBuf>,
    digest: String,
    /// The directories the environment names, then those of the host.
    environment: Vec<PathBuf>,
    host: Vec<PathBuf>,
    files: BTreeMap<PathBuf, Option<Stamp>>,
}

/// The directories the environment has Clang look for headers in (`CPATH` and
/// its relatives, which Xcode's launchers set too), those of a Linux host, and
/// the digest of what is there: the name and the stamp of each file, however
/// deep. A header that comes to be found before another changes it, like an
/// edit of one that is read. `trusted` has the directories of the compiler.
fn header_paths(cwd: &Path, order: &Order, trusted: &[PathBuf]) -> Result<SearchInputs, String> {
    let mut h = Hasher::derive_key("forge swift-frontend header paths");
    let (mut environment, mut host, mut count) = (Vec::new(), Vec::new(), 0);
    for name in HEADER_ENV {
        let Some(value) = std::env::var_os(name).filter(|value| !value.is_empty()) else { continue };
        h.field(name);
        for dir in std::env::split_paths(&value).map(|dir| cwd.join(dir)) {
            headers::key_tree(&mut h, &dir, &mut count).map_err(|e| format!("{name} gives the compiler files that are not in the key ({e})"))?;
            environment.extend(dir.canonicalize());
        }
    }
    let mut host_count = 0;
    for dir in headers::present(&order.host)? {
        headers::key_tree(&mut h, &dir, &mut host_count).map_err(|e| format!("{} is not in the key ({e})", dir.display()))?;
        host.extend(dir.canonicalize());
    }
    let mut files = BTreeMap::new();
    let mut pasted = BTreeSet::new();
    // The dependency file has no header of a `[system]` module. Take the
    // directories of the maps the command names like those it searches.
    let mut known: Vec<PathBuf> = trusted.iter().chain(&environment).chain(&host).cloned().collect();
    known.extend(order.search.iter().filter_map(|dir| dir.canonicalize().ok()));
    let inside = |path: &Path, known: &[PathBuf]| path.canonicalize().is_ok_and(|real| known.iter().any(|dir| real.starts_with(dir)));
    let mut reach = headers::Reach::default();
    let mut search = order.search.clone();
    // A link can move between two files that are both in the key.
    let link = |h: &mut Hasher, path: &Path| {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(path.canonicalize().map(PathBuf::into_os_string).unwrap_or_default().as_encoded_bytes());
    };
    for map in &order.module_maps {
        link(&mut h, map);
        // Clang looks for the headers of a map next to its name, which can be
        // a link into the compiler's directories.
        let named = |known: &[PathBuf]| inside(map, known) && map.parent().is_some_and(|dir| inside(dir, known));
        if named(trusted) && !inside(map, &environment) && !inside(map, &host) {
            continue;
        }
        let fail = |e: io::Error| format!("{}: {e}", map.display());
        if super::outputs::special(map) {
            return Err(format!("non-regular module map: {}", map.display()));
        }
        files.insert(map.clone(), stamp(map));
        let bytes = fs::read(map).map_err(fail)?;
        h.field(map.as_os_str().as_encoded_bytes());
        h.field(hash::hex_of(&bytes));
        let dir = map.parent().unwrap_or(Path::new("/"));
        link(&mut h, dir);
        if reach.named_map(map, &String::from_utf8_lossy(&bytes))? && !inside(dir, &known) {
            known.push(dir.canonicalize().map_err(fail)?);
            search.push(dir.into());
        }
    }
    // SwiftPM regenerates its module directories on a clean build. Hash
    // names and contents, including missing directories, not fresh inodes.
    super::search_tree(&search, count, super::SearchKind::Package, |path, entry| {
        // With the native engine, the module being emitted can share a
        // directory with imports. Its own outputs are never known inputs
        // when checking the dependency file.
        if path.file_stem().and_then(OsStr::to_str).is_some_and(|stem| stem == order.module || stem.strip_suffix(".abi") == Some(&order.module))
            && matches!(path.extension().and_then(OsStr::to_str), Some("swiftmodule" | "swiftdoc" | "swiftsourceinfo" | "json"))
            && order.others.iter().any(|name| Path::new(name) == path)
        {
            return Ok(());
        }
        h.field(path.as_os_str().as_encoded_bytes());
        match entry {
            super::SearchEntry::Link(_) => return Err(format!("symlink in Swift package search path: {}", path.display())),
            super::SearchEntry::Missing => h.field("absent"),
            super::SearchEntry::Directory => h.field("directory"),
            super::SearchEntry::File(bytes) => {
                // A C header may use a clock macro or a file query even
                // when the dependency file lists no additional input. Clang
                // also reads one with a NUL.
                if !headers::is_binary(&bytes) || headers::is_map(path) {
                    let text = String::from_utf8_lossy(&bytes);
                    // Module maps have their own lexer, including for NULs.
                    let lines = (!headers::is_map(path)).then(|| headers::joined_lines(&text));
                    let text = lines.as_deref().unwrap_or(&text);
                    if let Some(name) = super::context_macro(text) {
                        return Err(format!("{name} depends on inputs outside the key"));
                    }
                    // Private C headers often define unrelated token
                    // pastes. Only a header actually read can affect us.
                    if super::pasting_header(text) {
                        pasted.insert(path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))?);
                    }
                    reach.file(path, text)?;
                }
                h.field("file");
                files.insert(path.to_path_buf(), stamp(path));
                h.field(hash::hex_of(&bytes));
            }
        }
        Ok(())
    })?;
    reach.check(|path| inside(path, &known), !pasted.is_empty())?;
    reach.outside().for_each(|path| link(&mut h, path));
    Ok(SearchInputs { pasted, digest: h.hex(), environment, host, files })
}

struct Key {
    hex: String,
    salt: String,
    cwd: PathBuf,
    /// The files in the key.
    files: BTreeMap<PathBuf, Option<Stamp>>,
    /// Where the files of swiftc and of the SDK are, and those of
    /// [`header_paths`].
    roots: Vec<PathBuf>,
    /// The digest of [`header_paths`], for a command that looks for headers.
    headers: Option<String>,
    absent_plugins: Vec<PathBuf>,
    resources: BTreeMap<PathBuf, Option<String>>,
}

impl Key {
    fn prepare(order: &mut Order, shim: &Shim, forge: bool) -> Result<Key, String> {
        if let Some(why) = &order.no_store {
            return Err(why.clone());
        }
        let cwd = std::env::current_dir().map_err(|e| format!("the working directory: {e}"))?;
        let sdk = order.sdk.as_ref().map(|sdk| cwd.join(sdk));
        let beside = if linux_target(&order.target) { headers::beside(&shim.real, false)? } else { Vec::new() };
        let mut h = Hasher::derive_key("forge store v2 forge swift-frontend");
        h.field(NAMESPACE);
        let salt = salt("forge store v2 forge swift-frontend salt").ok_or("no digest of forge itself")?;
        h.field(&salt);
        h.field([forge as u8, shim.settings.embed_ir as u8, shim.settings.line_tables as u8]);
        h.field(cwd.as_os_str().as_encoded_bytes());
        let mut compiler = Hasher::derive_key("forge swift frontend compiler v1");
        let mut roots = compiler_roots(&mut compiler, &shim.real, sdk.as_deref(), linux_target(&order.target))?;
        if let (Some(host), Some(sysroot)) = (&sdk, &order.clang_sysroot)
            && host != sysroot
        {
            // Xcode may supply its host SDK to Swift while SwiftPM gives
            // Clang a separate Linux SDK. Account for both in the key.
            let expected = shim.real.ancestors().nth(5).map(|p| p.join("Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"));
            if !shim.real.ends_with("Toolchains/XcodeDefault.xctoolchain/usr/bin/swift-frontend")
                || host.canonicalize().ok().is_none_or(|path| Some(path) != expected.and_then(|p| p.canonicalize().ok()))
            {
                return Err("untracked Swift host SDK for Linux".into());
            }
            roots.extend(super::key_the_compiler(&mut compiler, &shim.real, host)?);
        }
        let mut resources = BTreeMap::new();
        if linux_target(&order.target) {
            if order.clang_sysroot.is_none() {
                order.clang_sysroot = sdk.filter(|path| path.parent().is_some());
            }
            if order.clang_sysroot.is_some() {
                order.host = beside;
            }
            let root = order.resources.as_ref().map(|dir| cwd.join(dir)).filter(|dir| !roots.contains(dir));
            resources = super::linux_resources(root.as_deref(), order.clang_sysroot.as_deref())?;
            for (file, digest) in &resources {
                compiler.field(file.as_os_str().as_encoded_bytes());
                compiler.field(digest.as_deref().unwrap_or(""));
            }
        }
        let compiler = compiler.hex();
        h.field(&compiler);
        for arg in &order.key {
            h.field(arg);
        }
        h.field([0]);
        for name in HEADER_ENV {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        // (With every module named, only their own compilations look for
        // headers, and what these found is in the modules.)
        let mut files = BTreeMap::new();
        let headers = if order.explicit {
            None
        } else {
            // The selected platform and toolchain already enter the key
            // by version. SwiftPM also passes their library search paths.
            if order.target.contains("-apple-macos") {
                order.search.retain(|p| !p.canonicalize().is_ok_and(|real| roots.iter().any(|r| real.starts_with(r))));
                order.search.sort_unstable();
                order.search.dedup();
            }
            let search = header_paths(&cwd, order, &roots)?;
            let (digest, dirs) = (search.digest, search.environment);
            files = search.files;
            h.field(&digest);
            // Share implicit modules across primaries. Debug objects name
            // their PCMs by path, so dsymutil needs them even on Store hits.
            // A same-size edit within a second can fool Clang's validation,
            // but changes the header digest and selects a fresh directory.
            if dirs.iter().any(|dir| dir.is_dir()) && !order.args.iter().any(|a| a == "-module-cache-path") {
                let mut modules = Hasher::derive_key("forge swift Clang modules v1");
                modules.field(&compiler);
                modules.field(&digest);
                modules.field(&order.target);
                for root in &roots {
                    modules.field(root.as_os_str().as_encoded_bytes());
                }
                let root = cwd.join(crate::store::forge_home()).join("cache").join(crate::frontend_cache::SWIFT);
                order.module_lease = Some(crate::frontend_cache::lease(&root).map_err(|e| format!("{}: {e}", root.display()))?);
                let cache = root.join(modules.hex());
                let meta = crate::store::create_private_dir_all(&cache).and_then(|()| fs::metadata(&cache))
                    .map_err(|e| format!("{}: {e}", cache.display()))?;
                crate::frontend_cache::touch(&cache);
                // Rebuild if the cache was cleared while the Store survived.
                h.field(cache.as_os_str().as_encoded_bytes());
                h.field(meta.dev().to_le_bytes());
                h.field(meta.ino().to_le_bytes());
                order.args.extend(["-module-cache-path".into(), cache.to_str().ok_or("non-UTF-8 module cache path")?.into()]);
            }
            roots.extend(dirs);
            roots.extend(search.host);
            Some(digest)
        };
        if let Some(gone) = order.mapped.iter().find(|path| !cwd.join(path).exists()) {
            return Err(format!("the map of the modules names {}, which is not there", gone.display()));
        }
        let mut absent_plugins = Vec::new();
        for dir in order.plugins.iter().map(|dir| cwd.join(dir)) {
            let known = match dir.canonicalize() {
                Ok(real) => roots.iter().any(|root| real.starts_with(root)),
                Err(e) if linux_target(&order.target) && e.kind() == io::ErrorKind::NotFound => {
                    // Linux drivers include /usr/local even on systems
                    // without plugins there. A new directory changes this.
                    h.field("absent-plugin");
                    h.field(dir.as_os_str().as_encoded_bytes());
                    absent_plugins.push(dir.clone());
                    true
                }
                Err(_) => roots.iter().map(PathBuf::as_path).chain([shim.mirror.root()]).any(|root| dir.starts_with(root)),
            };
            if !known {
                return Err(format!("the macros of {} are not in the key", dir.display()));
            }
        }
        let written: Vec<PathBuf> = order.objects.iter().chain(&order.others).map(|o| cwd.join(o)).collect();
        for name in &order.names {
            let path = cwd.join(name);
            if files.contains_key(&path) || written.contains(&path) || name.as_os_str().is_empty() {
                continue;
            }
            // (The copy of the toolchain is made of links into it.)
            let Ok(real) = path.canonicalize() else { continue };
            if roots.iter().any(|root| real.starts_with(root)) || real == shim.real {
                continue;
            }
            if !real.is_file() {
                continue;
            }
            let before = stamp(&path);
            let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            h.field(path.as_os_str().as_encoded_bytes());
            h.field(hash::hex_of(&bytes));
            files.insert(path, before);
        }
        Ok(Key { hex: h.hex(), salt, cwd, files, roots, headers, absent_plugins, resources })
    }

    /// Why what was compiled since is not what the key names, if it is not.
    fn check(&self, order: &Order, dir: &Path) -> Result<(), String> {
        if !self.resources.is_empty() {
            let root = order.resources.as_ref().map(|dir| self.cwd.join(dir)).filter(|dir| !self.roots.contains(dir));
            if super::linux_resources(root.as_deref(), order.clang_sysroot.as_deref())? != self.resources {
                return Err("the Swift runtime resources changed while compiling".into());
            }
        }
        if let Some((path, _)) = self.files.iter().find(|(path, before)| before.is_none() || stamp(path) != **before) {
            return Err(format!("{} changed while it compiled", path.display()));
        }
        if let Some(path) = self.absent_plugins.iter().find(|p| !matches!(fs::metadata(p), Err(e) if e.kind() == io::ErrorKind::NotFound)) {
            return Err(format!("{} appeared while compiling", path.display()));
        }
        let mut pasted = BTreeSet::new();
        if let Some(before) = &self.headers {
            let paths = header_paths(&self.cwd, order, &self.roots)?;
            if *before != paths.digest {
                return Err("a header or module search path changed while it compiled".into());
            }
            pasted = paths.pasted;
        }
        let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let known: BTreeSet<PathBuf> = self.files.keys().chain(self.resources.keys()).map(|f| real(f)).collect();
        let own = order.ask_dependencies.then(|| dir.join(OWN_DEPS));
        // The compiled modules of the package and of its dependencies, read
        // when a header asks for them: those of the SDK have the SDK's.
        let mut modules = None;
        let mut in_a_module = |header: &Path| -> Result<bool, String> {
            if modules.is_none() {
                let mut read = Vec::new();
                for (pcm, map) in &order.clang_modules {
                    let (pcm, map) = (self.cwd.join(pcm), self.cwd.join(map));
                    if self.files.contains_key(&pcm) && !self.roots.iter().any(|root| real(&map).starts_with(root)) {
                        read.push((fs::read(&pcm).map_err(|e| format!("{}: {e}", pcm.display()))?, map));
                    }
                }
                modules = Some(read);
            }
            let path = real(header);
            Ok(modules.iter().flatten().any(|(pcm, map)| {
                let names = names_in_module(header, map).into_iter().map(<[u8]>::to_vec);
                names.chain(names_in_module(&path, &real(map)).into_iter().map(<[u8]>::to_vec)).any(|name| made_from(pcm, &name))
            }))
        };
        for file in order.dependencies.iter().map(PathBuf::from).chain(own) {
            let text = fs::read_to_string(file).map_err(|e| format!("the files the frontend read: {e}"))?;
            let read = dependencies(&text);
            if read.is_empty() {
                return Err("the frontend does not say which files it read".into());
            }
            for named in read.iter().map(|f| self.cwd.join(f)).collect::<BTreeSet<_>>() {
                let path = real(&named);
                if pasted.contains(&path) {
                    return Err(format!("{} can paste tokens that depend on inputs outside the key", path.display()));
                }
                if known.contains(&path) || self.roots.iter().any(|root| path.starts_with(root)) {
                    continue;
                }
                // The headers of a Clang module are in the compiled module,
                // which is in the key. One that is in none was read on its
                // own, and the next build would not see an edit of it.
                if !in_a_module(&named)? {
                    return Err(format!("it reads {}, which is not in the key", path.display()));
                }
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------- compilation

struct Shim {
    mirror: Mirror,
    real: PathBuf,
    settings: Settings,
    explain: bool,
    /// The environment forge was run in, which the frontend gets.
    env: Vec<(OsString, OsString)>,
}

impl Shim {
    fn say(&self, what: std::fmt::Arguments) {
        if !self.explain {
            return;
        }
        match self.settings.log {
            true => self.mirror.say(&what.to_string()),
            false => eprintln!("forge swiftc: {what}"),
        }
    }

    /// Runs the toolchain's frontend.
    fn frontend(&self, args: &[String]) -> io::Result<std::process::Output> {
        let mut command = Command::new(&self.real);
        command.args(args).env_clear().envs(self.env.iter().map(|(name, value)| (name, value)));
        output(&mut command)
    }

    /// Makes the files of the order.
    fn compile(&self, order: &mut Order) -> End {
        let forge = self.settings.mode == Mode::Forge && order.no_forge.is_none();
        let key = Key::prepare(order, self, forge);
        let label = order.module.clone();
        if let (Mode::Forge, Some(why)) = (self.settings.mode, &order.no_forge) {
            self.say(format_args!("{label}: swiftc compiles: {why}"));
        }
        let key = key.map_err(|why| self.say(format_args!("{label}: not stored: {why}"))).ok();
        let store = key.as_ref().and_then(|_| {
            Store::open(&Store::default_root()).map(Arc::new).map_err(|e| self.say(format_args!("{label}: not stored: the store: {e}"))).ok()
        });
        if !forge && store.is_none() {
            return End::Alone;
        }
        let _signals = Signals::catch();
        if let Some((store, key)) = store.as_ref().zip(key.as_ref())
            && let Some((by, said)) = ["Forge", "Forge and swiftc", "swiftc"].into_iter().filter(|by| forge || *by == "swiftc").find_map(|by| {
                OBJECTS.restore_all(store, &key.hex, &order.outputs(by), super::stays).filter(|(producer, _)| producer == by)
            })
        {
            let _ = io::stderr().write_all(&said);
            self.say(format_args!("{label}: from the store ({}, compiled by {by})", objects(order.objects.len())));
            return End::Done;
        }
        // The native frontend includes the object path in __swift_modhash.
        let temp = match PrivateDir::for_output("swift", Path::new(&order.objects[0])) {
            Ok(temp) => temp,
            Err(e) => {
                self.say(format_args!("{label}: swiftc compiles: no temporary directory: {e}"));
                return End::Alone;
            }
        };
        let private = match order.stage(temp.path()) {
            Ok(paths) => paths,
            Err(e) => {
                self.say(format_args!("{label}: swiftc compiles: cannot stage outputs: {e}"));
                return End::Alone;
            }
        };
        let mut lasting = true;
        let known = store.as_ref().zip(key.as_ref()).map(|(store, key)| ByIr { store: store.clone(), objects: &OBJECTS, salt: key.salt.clone() });
        let made = match forge.then(|| self.forge(order, temp.path(), known)) {
            Some(Ok(made)) => Some(made),
            Some(Err(Failure::Stopped(status))) => return End::Status(status),
            Some(Err(Failure::Refused { reason: why, lasting: again })) => {
                self.say(format_args!("{label}: swiftc compiles: {why}"));
                lasting = again;
                None
            }
            None => None,
        };
        let complete = made.as_ref().is_some_and(Made::complete);
        let by = made.as_ref().map_or("swiftc", |m| m.producer);
        let started = Instant::now();
        let (said, how) = match &made {
            Some(made) if complete => (made.said.clone(), made.how.clone()),
            // swiftc's objects, then Forge's over those it made.
            _ => {
                // No file left by a failed IR job may fill a hole in a retry.
                if forge {
                    for path in private.iter().skip(order.objects.len()).chain([&temp.path().join(OWN_DEPS)]) {
                        if let Err(e) = fs::remove_file(path)
                            && e.kind() != io::ErrorKind::NotFound
                        {
                            return End::Alone;
                        }
                    }
                }
                let Ok(out) = order.command(None, temp.path()).and_then(|args| self.frontend(&args)) else { return End::Alone };
                if !out.status.success() {
                    // Let the original command write its diagnostics at their requested paths.
                    return if stopped(out.status) { End::Status(out.status) } else { End::Alone };
                }
                let _ = io::stdout().write_all(&out.stdout);
                lasting &= out.stdout.is_empty();
                let how = format!("compiled by swiftc in {:.1} ms ({})", started.elapsed().as_secs_f64() * 1e3, objects(order.objects.len()));
                (out.stderr, made.as_ref().map_or(how.clone(), |made| format!("{}; {how}", made.how)))
            }
        };
        let bytes = match order.capture(temp.path(), private, made) {
            Ok(bytes) => bytes,
            Err(e) => {
                self.say(format_args!("{label}: swiftc compiles: incomplete private outputs: {e}"));
                return End::Alone;
            }
        };
        let outputs = order.outputs(by);
        let kept = store.as_ref().zip(key.as_ref()).map(|(store, key)| {
            if !lasting {
                return Err("the next time may go otherwise".to_string());
            }
            key.check(order, temp.path())?;
            match OBJECTS.put_outputs(store, &key.hex, &outputs, &bytes, by, &said) {
                Ok(true) => Ok(()),
                Ok(false) => Err("a collection of the store runs (forge store gc)".into()),
                Err(e) => Err(e.to_string()),
            }
        });
        for ((_, dest), data) in outputs.iter().zip(&bytes) {
            let written = if super::stays(dest) { write_changed(dest, data) } else { crate::ir_front_end::write_object(dest, data) };
            if let Err(e) = written {
                self.say(format_args!("{label}: cannot write {}: {e}", dest.display()));
                return End::Alone;
            }
        }
        let _ = io::stderr().write_all(&said);
        let kept = match kept {
            Some(Ok(())) => ", stored".to_string(),
            Some(Err(why)) => format!(", not stored: {why}"),
            None => String::new(),
        };
        self.say(format_args!("{label}: {how}{kept}"));
        End::Done
    }

    /// Has the frontend write the LLVM IR and the other files, and compiles
    /// the IR.
    fn forge(&self, order: &Order, dir: &Path, known: Option<ByIr>) -> Result<Made, Failure> {
        let alone = |why: String| refused(why, false);
        let files = order.ir_files(dir);
        let started = Instant::now();
        let args = order.ir_command(&self.real, &files, dir).map_err(|e| alone(e.to_string()))?;
        let mut out = self.frontend(&args).map_err(|e| alone(format!("the frontend: {e}")))?;
        if stopped(out.status) {
            return Err(Failure::Stopped(out.status));
        }
        if !out.status.success() || !out.stdout.is_empty() {
            let plain = order.command(Some(&files), dir).map_err(|e| alone(e.to_string()))?;
            if plain != args {
                for file in &files {
                    let _ = fs::remove_file(file);
                }
                out = self.frontend(&plain).map_err(|e| alone(format!("the frontend: {e}")))?;
                if stopped(out.status) {
                    return Err(Failure::Stopped(out.status));
                }
            }
        }
        if !out.status.success() || !out.stdout.is_empty() {
            // Its own command says what is wrong.
            return Err(alone(format!("the frontend does not write its LLVM IR: {}", out.status)));
        }
        let wrote = started.elapsed();
        let modules = files.clone();
        let (level, embed, jobs) = (order.level, self.settings.embed_ir, order.jobs);
        let started = Instant::now();
        let compiled = guarded(timeout(), move || Ok(compile_all(SourceLang::C, &modules, jobs, level, embed, known.as_ref())))?;
        let took = started.elapsed();
        let (mut functions, mut payload, mut stored, mut made) = (0, 0, 0, Vec::new());
        for (compiled, object) in compiled.into_iter().zip(&order.objects) {
            made.push(match compiled {
                Ok(partition) => {
                    let done = partition.compiled;
                    if partition.swift_optnone {
                        let name = Path::new(object).file_name().unwrap_or_default().to_string_lossy();
                        self.say(format_args!("{}: Forge compiles {name} at O0 (optnone, no .forge.ir)", order.module));
                    }
                    (functions, payload, stored) = (functions + done.functions, payload + done.payload, stored + partition.stored as usize);
                    Some(done.object)
                }
                Err(why) => {
                    let name = Path::new(object).file_name().unwrap_or_default().to_string_lossy();
                    self.say(format_args!("{}: swiftc compiles {name}: {why}", order.module));
                    None
                }
            });
        }
        let count = made.iter().flatten().count();
        let missing: Vec<usize> = (0..made.len()).filter(|&n| made[n].is_none()).collect();
        if count == 0 {
            let started = Instant::now();
            let Some(native) = self.native_objects(order, &files, &missing)? else {
                return Err(refused("Forge compiles none of its objects".into(), true));
            };
            let how = format!(
                "swiftc compiled {} from optimized IR in {:.1} ms (swiftc wrote the IR in {:.1} ms)",
                objects(missing.len()),
                started.elapsed().as_secs_f64() * 1e3,
                wrote.as_secs_f64() * 1e3
            );
            return Ok(Made { objects: native.into_iter().map(Some).collect(), producer: "swiftc", said: out.stderr, how });
        }
        let mut how = format!(
            "compiled by Forge in {:.1} ms ({}{}, {functions} functions; swiftc wrote the IR in {:.1} ms{})",
            took.as_secs_f64() * 1e3,
            objects(count),
            if stored > 0 { format!(", {stored} with the IR of a stored one") } else { String::new() },
            wrote.as_secs_f64() * 1e3,
            match payload {
                0 if stored == count => String::new(),
                0 => "; no .forge.ir".into(),
                _ => format!("; {payload} bytes of .forge.ir"),
            }
        );
        let mixed = !missing.is_empty();
        if mixed {
            let started = Instant::now();
            if let Some(native) = self.native_objects(order, &files, &missing)? {
                for (&n, bytes) in missing.iter().zip(native) {
                    made[n] = Some(bytes);
                }
                how.push_str(&format!("; swiftc compiled {} from optimized IR in {:.1} ms", objects(missing.len()), started.elapsed().as_secs_f64() * 1e3));
            }
        }
        Ok(Made { objects: made, said: out.stderr, how, producer: if mixed { "Forge and swiftc" } else { "Forge" } })
    }

    fn native_objects(&self, order: &Order, files: &[PathBuf], missing: &[usize]) -> Result<Option<Vec<Vec<u8>>>, Failure> {
        order.finish(&self.real, files, missing, |args| self.frontend(args))
    }
}

impl Order {
    /// Ask the same backend to finish only the rejected partitions. The
    /// frontend already completed type checking and LLVM optimization.
    /// A failure or a new diagnostic requests a normal source compilation.
    fn finish(
        &self,
        real: &Path,
        files: &[PathBuf],
        missing: &[usize],
        run: impl Fn(&[String]) -> io::Result<std::process::Output> + Sync,
    ) -> Result<Option<Vec<Vec<u8>>>, Failure> {
        let apple = self.target.contains("-apple-macos") && real.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend");
        let linux = linux_target(&self.target) && real.ends_with("bin/swift-frontend") && super::swift_prefix(real).is_some();
        if !apple && !linux {
            return Ok(None);
        }
        let results = super::side_by_side(self.jobs, missing, |n| {
            let obj = files[n].with_extension("native.o");
            let mut args = vec!["-frontend".into(), "-c".into(), "-disable-llvm-optzns".into()];
            args.extend_from_slice(&self.backend);
            args.extend([files[n].to_string_lossy().into_owned(), "-o".into(), obj.to_string_lossy().into_owned()]);
            run(&args).map(|out| (out, obj))
        });
        let mut objects = Vec::new();
        for result in results {
            let Ok((out, path)) = result else { continue };
            if stopped(out.status) {
                return Err(Failure::Stopped(out.status));
            }
            if out.status.success()
                && out.stdout.is_empty()
                && out.stderr.is_empty()
                && let Ok(bytes) = fs::read(&path)
                && is_object(&bytes).is_ok()
            {
                objects.push(bytes);
            }
        }
        Ok((objects.len() == missing.len()).then_some(objects))
    }
}

/// A direct primary has the same code generation requirements as the
/// corresponding driver job. Parse it with the same option whitelist.
pub(super) fn finish_primary(unit: &super::Unit, ir: &Path) -> Result<Option<Vec<u8>>, Failure> {
    let real = Path::new(&unit.argv[0]);
    let mut args = unit.argv[1..].to_vec();
    args.extend(["-o".to_owned(), unit.planned.clone()]);
    let Ok(order) = Order::read(args, &Settings::new(Mode::Forge, false)) else { return Ok(None) };
    if order.no_forge.is_some() || !order.others.is_empty() || order.objects.len() != 1 {
        return Ok(None);
    }
    let made = order.finish(real, &[ir.to_owned()], &[0], |args| output(Command::new(real).args(args)))?;
    Ok(made.and_then(|mut objects| objects.pop()))
}

/// What Forge made of an order.
struct Made {
    /// Which backend produced the objects, including native IR jobs.
    producer: &'static str,
    /// The objects, but those it refused.
    objects: Vec<Option<Vec<u8>>>,
    /// What the frontend said.
    said: Vec<u8>,
    how: String,
}

impl Made {
    fn complete(&self) -> bool {
        self.objects.iter().all(Option::is_some)
    }
}

/// How an order ends.
enum End {
    Done,
    /// As the frontend did.
    Status(ExitStatus),
    /// The frontend has to run it alone.
    Alone,
}

fn objects(n: usize) -> String {
    format!("{n} object{}", if n == 1 { "" } else { "s" })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(line_tables: bool) -> Settings {
        Settings { line_tables, ..Settings::new(Mode::Forge, true) }
    }

    fn read(line: &str) -> Result<Order, Option<String>> {
        Order::read(line.split_whitespace().map(String::from).collect(), &settings(false))
    }

    const HEAD: &str = "-frontend -c";
    const TAIL: &str = "-module-name m -target arm64-apple-macosx14.0 -sdk /sdk -O";

    #[test]
    fn linux_driver_and_frontend_share_the_sdk_policy() {
        let dir = PrivateDir::new("linux-swift").unwrap();
        let root = dir.path().canonicalize().unwrap();
        for path in ["bin/swift-frontend", "lib/swift/linux/Swift.swiftmodule", "include/user.h", "sysroot/usr/include/user.h", "main.swift"] {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "test").unwrap();
        }
        let shim = Shim {
            mirror: Mirror::of(&root.join("m/usr/bin/swift-frontend")).unwrap(),
            real: root.join("bin/swift-frontend"),
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let build = |target: &str, extra: &str| {
            let mut order = read(&format!("{HEAD} {}/main.swift -module-name demo -target {target} -O -o main.o {extra}", root.display())).unwrap();
            order.host = vec![root.join("host/include")];
            Key::prepare(&mut order, &shim, false)
        };
        let resources = root.join("sysroot/usr/lib/swift");
        let flag = format!("-resource-dir {}", resources.display());
        let target = "aarch64-unknown-linux-gnu";
        let initial = build(target, &flag).unwrap();
        fs::create_dir_all(resources.join("linux")).unwrap();
        let path = resources.join("linux/Example.swiftmodule");
        fs::write(&path, "x").unwrap();
        let present = build(target, &flag).unwrap();
        assert_ne!(present.hex, initial.hex);
        fs::write(&path, "y").unwrap();
        assert_ne!(build(target, &flag).unwrap().hex, present.hex);
        let first = build("aarch64-unknown-linux-gnu", "").unwrap();
        assert!(first.roots.iter().any(|r| root.join("lib/swift/linux/Swift.swiftmodule").starts_with(r)));
        for file in ["main.swift", "include/user.h"] {
            assert!(!first.roots.iter().any(|r| root.join(file).starts_with(r)));
        }
        let sysroot = build("aarch64-unknown-linux-gnu", &format!("-sdk {}/sysroot", root.display())).unwrap();
        assert_ne!(first.hex, sysroot.hex);
        assert!(sysroot.resources.contains_key(&root.join("sysroot/usr/include/user.h")));
        assert!(!sysroot.roots.iter().any(|r| root.join("sysroot/usr/include/user.h").starts_with(r)));
        let sdk = root.join("sysroot");
        let paired = format!("-sdk {0} {flag} -Xcc --sysroot -Xcc {0}", sdk.display());
        let cross = build(target, &paired).unwrap();
        assert_ne!(cross.hex, sysroot.hex);
        assert!(cross.resources.contains_key(&path));
        assert!(!cross.roots.iter().any(|r| sdk.join("usr/include/user.h").starts_with(r)));
        // SwiftPM can omit the Swift SDK argument for a Linux package.
        let clang = format!("{flag} -Xcc --sysroot -Xcc {}", sdk.display());
        // The Xcode launcher can also supply its host SDK independently.
        let tools = root.join("Toolchains/XcodeDefault.xctoolchain/usr/bin/swift-frontend");
        let host = root.join("Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk");
        fs::create_dir_all(tools.parent().unwrap()).unwrap();
        fs::write(&tools, "test").unwrap();
        fs::create_dir_all(&host).unwrap();
        let host_settings = host.join("SDKSettings.json");
        fs::write(&host_settings, "v1").unwrap();
        let xcode = Shim {
            mirror: Mirror::of(&root.join("x/usr/bin/swift-frontend")).unwrap(),
            real: tools,
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let using_host = |sdk: &Path| {
            let cmd = format!("{HEAD} {}/main.swift -module-name demo -target {target} -O -o main.o -sdk {} {clang}", root.display(), sdk.display());
            Key::prepare(&mut read(&cmd).unwrap(), &xcode, true)
        };
        assert!(using_host(&root).is_err());
        assert!(build(target, &format!("-sdk {} {clang}", host.display())).is_err());
        let host_key = using_host(&host).unwrap();
        assert!(host_key.resources.contains_key(&path));
        fs::write(&host_settings, "v2").unwrap();
        assert_ne!(using_host(&host).unwrap().hex, host_key.hex);
        let header = sdk.join("usr/include/user.h");
        let alias = sdk.join("usr/include/alias.h");
        std::os::unix::fs::symlink("user.h", &alias).unwrap();
        let initial = build(target, &clang).unwrap();
        assert!(initial.resources.contains_key(&header));
        fs::write(&header, "new!").unwrap();
        assert_ne!(build(target, &clang).unwrap().hex, initial.hex);
        let before = build(target, &clang).unwrap();
        fs::write(sdk.join("usr/include/module.modulemap"), "module New {}").unwrap();
        assert_ne!(build(target, &clang).unwrap().hex, before.hex);
        fs::remove_file(&alias).unwrap();
        std::os::unix::fs::symlink("../../../include/user.h", &alias).unwrap();
        assert!(build(target, &clang).is_err());
        fs::remove_file(&alias).unwrap();
        for flags in [
            format!("-sdk {} -Xcc --sysroot -Xcc /other", sdk.display()),
            format!("{clang} -Xcc --sysroot -Xcc {}", sdk.display()),
            format!("-Xcc --sysroot -Xcc {}", sdk.display()),
            "-sdk . -Xcc --sysroot -Xcc .".into(),
            format!("-sdk {0} -Xcc --sysroot -Xcc {0} -Xcc -include -Xcc hidden.h", sdk.display()),
        ] {
            assert!(build(target, &flags).is_err(), "{flags}");
        }
        assert!(build("arm64-apple-macosx14.0", "").is_err());
        assert!(build("arm64-apple-ios17.0", "").is_err());
    }

    #[test]
    fn native_ir_requires_a_quiet_backend_and_a_complete_object() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::Output;

        let order = read(&format!("{HEAD} -primary-file a.swift b.swift {TAIL} -o a.o")).unwrap();
        let dir = PrivateDir::new("swift-test").unwrap();
        let ir = [dir.path().join("3.ll")];
        let real = Path::new("/sdk/XcodeDefault.xctoolchain/usr/bin/swift-frontend");
        let object = object::write::Object::new(object::BinaryFormat::MachO, object::Architecture::Aarch64, object::Endianness::Little).write().unwrap();
        let test = |status, stdout: &[u8], stderr: &[u8], bytes: &[u8]| {
            order.finish(real, &ir, &[0], |args| {
                assert_eq!(&args[..3], ["-frontend", "-c", "-disable-llvm-optzns"]);
                assert_eq!(&args[3..args.len() - 3], TAIL.split_whitespace().collect::<Vec<_>>());
                assert_eq!(Path::new(&args[args.len() - 3]), &ir[0]);
                assert_eq!(&args[args.len() - 2], "-o");
                let path = Path::new(args.last().unwrap());
                assert_eq!(path, dir.path().join("3.native.o"));
                fs::write(path, bytes)?;
                Ok(Output { status: ExitStatus::from_raw(status), stdout: stdout.into(), stderr: stderr.into() })
            })
        };
        assert!(matches!(test(0, b"", b"", &object), Ok(Some(objects)) if objects == [object.clone()]));
        assert!(matches!(test(0, b"time", b"", &object), Ok(None)));
        assert!(matches!(test(0, b"", b"warning", &object), Ok(None)));
        assert!(matches!(test(0, b"", b"", b"invalid"), Ok(None)));
        assert!(matches!(test(1 << 8, b"", b"", &object), Ok(None)));
        assert!(matches!(test(libc::SIGTERM, b"", b"", &object), Err(Failure::Stopped(_))));
        let other = Path::new("/other/bin/swift-frontend");
        assert!(matches!(order.finish(other, &ir, &[0], |_| panic!("unexpected backend")), Ok(None)));
    }

    #[test]
    fn system_headers_are_scanned_at_every_clang_line_ending() {
        let dir = PrivateDir::new("swift-headers").unwrap();
        let root = dir.path();
        let lib = root.join("CFoo");
        fs::create_dir(&lib).unwrap();
        fs::write(lib.join("module.modulemap"), "module CFoo [system] { header \"shim.h\" }\n").unwrap();
        fs::write(lib.join("config-debug.h"), "#include \"values.h\"\n").unwrap();
        fs::write(root.join("values.h"), "").unwrap();
        let order = Order { search: vec![lib.clone()], ..Order::default() };
        for newline in ["\r", "\r\n", "\n\r", "\n"] {
            let text = format!("#define PAD 1{newline}#include \"../config.h\"{newline}");
            fs::write(lib.join("shim.h"), &text).unwrap();
            assert_eq!(super::super::quoted_includes(&text).unwrap(), ["../config.h"]);
            for linked in [false, true] {
                let config = root.join("config.h");
                if linked {
                    std::os::unix::fs::symlink("CFoo/config-debug.h", &config).unwrap();
                } else {
                    fs::write(&config, "").unwrap();
                }
                let err = header_paths(root, &order, &[]).err().unwrap_or_default();
                assert!(err.contains("a system module can read") && err.contains("config.h"), "{newline:?} {linked}: {err}");
                assert_eq!(err.contains("next to the link"), linked);
                fs::remove_file(config).unwrap();
            }
        }
    }

    #[test]
    fn concurrent_publication_cannot_change_the_bytes_kept_for_a_job() {
        let root = PrivateDir::new("swift-test").unwrap();
        let store = Store::open(&root.path().join("store")).unwrap();
        let (obj, module) = (root.path().join("X.o"), root.path().join("X.swiftmodule"));
        let order = |flag: &str| {
            let line = format!("{HEAD} X.swift {TAIL} -D {flag} -o");
            let mut args: Vec<_> = line.split_whitespace().map(String::from).collect();
            args.extend([obj.display().to_string(), "-emit-module-path".into(), module.display().to_string()]);
            Order::read(args, &settings(false)).unwrap()
        };
        let object = |byte: u8| {
            let mut file = object::write::Object::new(object::BinaryFormat::MachO, object::Architecture::Aarch64, object::Endianness::Little);
            let section = file.section_id(object::write::StandardSection::Text);
            file.append_section_data(section, &[byte; 4], 4);
            file.write().unwrap()
        };
        let (mut a, mut b) = (order("LEFT"), order("RIGHT"));
        let (left, right) = (object(1), object(2));
        let (da, db) = (PrivateDir::for_output("swift", &obj).unwrap(), PrivateDir::for_output("swift", &obj).unwrap());
        assert_ne!(da.path(), db.path());
        let (pa, pb) = (a.stage(da.path()).unwrap(), b.stage(db.path()).unwrap());
        fs::write(&pa[1], b"left").unwrap();
        fs::write(&pb[0], &right).unwrap();
        fs::write(&pb[1], b"right").unwrap();
        let made = Made { producer: "Forge", objects: vec![Some(left.clone())], said: Vec::new(), how: String::new() };
        let (ka, kb) = (hash::hex_of(b"LEFT"), hash::hex_of(b"RIGHT"));
        let (oa, ob) = (a.outputs("Forge"), b.outputs("swiftc"));
        // Force B to replace both files after A has compared the object but
        // before A can retain its bytes. No timing assumptions or sleeps.
        fs::write(&obj, &left).unwrap();
        let compared = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                compared.wait();
                let bytes = b.capture(db.path(), pb, None).unwrap();
                assert!(OBJECTS.put_outputs(&store, &kb, &ob, &bytes, "swiftc", b"").unwrap());
                for ((_, path), data) in ob.iter().zip(bytes) {
                    write_changed(path, &data).unwrap();
                }
            });
            let unchanged = write_changed(&obj, &left);
            compared.wait();
            unchanged.unwrap();
            writer.join().unwrap();
        });
        assert_eq!(fs::read(&obj).unwrap(), right);
        let bytes = a.capture(da.path(), pa, Some(made)).unwrap();
        assert!(OBJECTS.put_outputs(&store, &ka, &oa, &bytes, "Forge", b"").unwrap());
        for (key, outputs, want, other) in [(&ka, &oa, left, "left"), (&kb, &ob, right, "right")] {
            fs::remove_file(&obj).unwrap();
            fs::remove_file(&module).unwrap();
            OBJECTS.restore_all(&store, key, outputs, super::super::stays).unwrap();
            assert_eq!(fs::read(&obj).unwrap(), want);
            assert_eq!(fs::read_to_string(&module).unwrap(), other);
        }
    }

    #[test]
    fn a_command_of_the_driver_s() {
        let order = read(&format!("{HEAD} a.swift b.swift {TAIL} -num-threads 4 -emit-dependencies-path a.d -o a.o -o b.o")).unwrap();
        assert_eq!((order.objects.as_slice(), order.others.as_slice()), (&["a.o".to_string(), "b.o".into()][..], &["a.d".to_string()][..]));
        assert_eq!((order.module.as_str(), order.jobs, order.level), ("m", 4, (3, OptSize::None)));
        assert_eq!(order.dependencies, ["a.d"]);
        assert!(!order.ask_dependencies && order.no_forge.is_none() && order.no_store.is_none(), "{order:?}");
        assert_eq!(order.names, [PathBuf::from("a.swift"), "b.swift".into()].into_iter().chain(order.names[2..].to_vec()).collect::<Vec<_>>());
        // For the IR, only the kind of output and the names of the objects change.
        let dir = PrivateDir::new("swift-test").unwrap();
        let ir = [dir.path().join("0.ll"), dir.path().join("1.ll")];
        let command = order.command(Some(&ir), dir.path()).unwrap();
        let expected = order.args.iter().map(|a| match a.as_str() {
            "-c" => "-emit-ir".to_string(),
            "a.o" => ir[0].to_string_lossy().into(),
            "b.o" => ir[1].to_string_lossy().into(),
            a => a.to_string(),
        });
        assert_eq!(command, expected.collect::<Vec<_>>());
        assert_eq!(order.command(None, dir.path()).unwrap(), order.args);
    }

    #[test]
    fn index_units_follow_objects_even_when_the_frontend_writes_ir() {
        let dir = PrivateDir::new("swift-index").unwrap();
        let ir = [dir.path().join("0.ll"), dir.path().join("1.ll")];
        let index = "-index-store-path store -index-system-modules -enable-cross-import-overlays";
        for explicit in [false, true] {
            let options = if explicit { "-index-unit-output-path one -index-unit-output-path two" } else { "" };
            let mut order = read(&format!("{HEAD} a.swift b.swift {TAIL} -num-threads 2 -emit-dependencies-path a.d -o a.o -o b.o {index} {options}")).unwrap();
            assert!(order.no_store.is_some() && order.no_forge.is_none());
            assert_eq!(order.command(None, dir.path()).unwrap(), order.args);
            let temp = PrivateDir::new("swift-index").unwrap();
            order.stage(temp.path()).unwrap();
            for outputs in [Some(&ir[..]), None] {
                let command = order.command(outputs, temp.path()).unwrap();
                let paths: Vec<_> = command.windows(2).filter_map(|pair| (pair[0] == "-index-unit-output-path").then_some(pair[1].as_str())).collect();
                assert_eq!(paths, if explicit { ["one", "two"] } else { ["a.o", "b.o"] });
            }
        }
    }

    #[test]
    fn what_the_frontend_runs_alone() {
        // Not optimized: nothing to say.
        assert!(matches!(read(&format!("{HEAD} a.swift -Onone -o a.o")), Err(None)));
        for (more, word) in [
            ("-an-option-of-tomorrow", "-an-option-of-tomorrow"),
            ("-an-option-of-tomorrow value", "-an-option-of-tomorrow"),
            ("x.sib", "x.sib"),
            ("-emit-module-path -", "no file"),
            ("-output-filelist /nowhere/list", "/nowhere/list"),
        ] {
            let Err(Some(why)) = read(&format!("{HEAD} a.swift {TAIL} -o a.o {more}")) else { panic!("{more}") };
            assert!(why.contains(word), "{more}: {why}");
        }
        for line in [format!("{HEAD} a.swift {TAIL}"), format!("{HEAD} {TAIL} -o a.o")] {
            assert!(matches!(read(&line), Err(Some(_))), "{line}");
        }
    }

    #[test]
    fn native_package_search_tracks_modules_and_rejects_unbounded_inputs() {
        let dir = PrivateDir::new("swift-search").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let path = |name: &str| root.join(name);
        for name in ["t/usr/bin/swift-frontend", "sdk/SDKSettings.json", "main.swift", "include/a.h", "modules/A.swiftmodule"] {
            fs::create_dir_all(path(name).parent().unwrap()).unwrap();
            fs::write(path(name), "one").unwrap();
        }
        let shim = Shim {
            mirror: Mirror::of(&path("m/usr/bin/swift-frontend")).unwrap(),
            real: path("t/usr/bin/swift-frontend"),
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let build = |more: &str| {
            let r = root.display();
            let args = format!(
                "{HEAD} {r}/main.swift -module-name test -target arm64-apple-macosx14.0 -sdk {r}/sdk -O -o main.o -I {r}/modules \
                 -Xcc -I -Xcc {r}/include -Xcc -F -Xcc {r}/frameworks -Xcc -isysroot -Xcc {r}/sdk -Xcc -g {more}"
            );
            Key::prepare(&mut read(&args).unwrap(), &shim, false).map(|key| key.hex)
        };
        let initial = build("").unwrap();
        for name in ["modules/A.swiftmodule", "include/a.h"] {
            fs::write(path(name), "two").unwrap();
            assert_ne!(initial, build("").unwrap());
            fs::write(path(name), "one").unwrap();
            assert_eq!(initial, build("").unwrap());
        }
        fs::create_dir(path("frameworks")).unwrap();
        assert_ne!(initial, build("").unwrap());
        for extra in ["-Xcc -I -Xcc relative", "-Xcc -isysroot -Xcc /other", "-Xcc -include -Xcc /other.h"] {
            assert!(build(extra).is_err(), "{extra}");
        }
        fs::write(path("include/a.h"), "#if __has_include(\"../extra.h\")\n#endif\n").unwrap();
        assert!(build("").unwrap_err().contains("__has_include"));
        fs::write(path("include/a.h"), "const char *stamp = __TIMESTAMP__;").unwrap();
        assert!(build("").is_err());
        fs::write(path("include/a.h"), "one").unwrap();
        assert!(build("-Xcc -DSTAMP=__TIMESTAMP__").is_err());
        assert!(build("-Xcc -DJOIN(a,b)=a##b").is_err());
    }

    #[test]
    fn headers_of_a_module_map_are_in_the_key_or_nothing_is_stored() {
        let dir = PrivateDir::new("swift-maps").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let path = |name: &str| root.join(name);
        let write = |name: &str, text: &str| {
            fs::create_dir_all(path(name).parent().unwrap()).unwrap();
            fs::write(path(name), text.replace("ROOT", root.to_str().unwrap())).unwrap();
        };
        for name in ["t/usr/bin/swift-frontend", "sdk/SDKSettings.json", "main.swift", "outer.h", "D/include/d.h", "C/shim.h"] {
            write(name, "one");
        }
        let shim = Shim {
            mirror: Mirror::of(&path("m/usr/bin/swift-frontend")).unwrap(),
            real: path("t/usr/bin/swift-frontend"),
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let order = || {
            let r = root.display();
            read(&format!(
                "{HEAD} {r}/main.swift -module-name test -target arm64-apple-macosx14.0 -sdk {r}/sdk -O -o main.o \
                 -Xcc -fmodule-map-file={r}/C/module.modulemap -Xcc -fmodule-map-file={r}/build/D.build/module.modulemap -Xcc -I -Xcc {r}/D/include"
            ))
            .unwrap()
        };
        let build = || Key::prepare(&mut order(), &shim, false);
        // SwiftPM writes the second next to the objects of the C target.
        write("build/D.build/module.modulemap", "module D { umbrella header \"ROOT/D/include/d.h\" export * }");
        write("C/module.modulemap", "module C [system] { header \"shim.h\" link \"c\" export * }");
        let initial = build().unwrap();
        for name in ["C/shim.h", "D/include/d.h", "C/module.modulemap"] {
            let text = fs::read_to_string(path(name)).unwrap();
            write(name, &format!("{text} "));
            assert_ne!(initial.hex, build().unwrap().hex, "{name}");
            write(name, &text);
            assert_eq!(initial.hex, build().unwrap().hex, "{name}");
        }
        write("build/D.build/d.o", "object");
        assert_eq!(initial.hex, build().unwrap().hex);
        // What Clang looks for next to a map.
        for name in ["build/D.build/D.apinotes", "build/D.build/module.private.modulemap", "C/C.apinotes"] {
            write(name, "module P {}");
            assert_ne!(initial.hex, build().unwrap().hex, "{name}");
            fs::remove_file(path(name)).unwrap();
        }
        // An edit while the frontend runs.
        let mut same = order();
        let key = Key::prepare(&mut same, &shim, false).unwrap();
        write(OWN_DEPS, "main.o : ROOT/C/shim.h ROOT/C/module.modulemap\n");
        key.check(&same, &root).unwrap();
        write("C/shim.h", "two");
        assert!(key.check(&same, &root).is_err());
        // A header out of the directories is in the dependency file, unless
        // its module is one of the system's.
        for (name, text) in [
            ("C/shim.h", "#include \"../outer.h\"\n"),
            ("C/shim.h", "#include \"ROOT/outer.h\"\n"),
            ("C/shim.h", "#import <ROOT/outer.h>\n"),
            ("C/shim.h", "#include <../outer.h>\n"),
            ("C/shim.h", "#include OUTER\n"),
            ("C/shim.h", "#define JOIN(a, b) a ## b\n"),
            ("C/module.modulemap", "module C SYSTEM { header \"../outer.h\" }"),
            ("C/module.modulemap", "module C SYSTEM { umbrella \"ROOT/build\" }"),
            ("C/sub/module.modulemap", "module E SYSTEM { textual header \"../../outer.h\" }"),
        ] {
            write("C/module.modulemap", "module C [system] { header \"shim.h\" }");
            write(name, &text.replace("SYSTEM", "[system]"));
            let why = build().err().unwrap_or_else(|| panic!("{name}: {text}"));
            assert!(why.contains("a system module can"), "{why}");
            write("C/module.modulemap", "module C { header \"shim.h\" }");
            write(name, &text.replace("SYSTEM", ""));
            build().unwrap_or_else(|why| panic!("{name}: {text}: {why}"));
            write("C/shim.h", "one");
            let _ = fs::remove_dir_all(path("C/sub"));
        }
        // A path that comes back to one of them is known.
        write("C/module.modulemap", "module C [system] { header \"../C/shim.h\" header \"shim.h\" }");
        write("C/shim.h", "#include \"../D/include/d.h\"\n");
        build().unwrap();
        // A header can say that it is the system's.
        write("C/module.modulemap", "module C { header \"shim.h\" }");
        write("C/shim.h", "#pragma GCC system_header\n#include \"../outer.h\"\n");
        assert!(build().is_err());
        write("C/shim.h", "one");
        for map in ["extern module E \"ROOT/e.modulemap\"", "extern module E \"../e.modulemap\"", "extern module E \"other\"", "module C { header }"] {
            write("e.modulemap", "module E {}");
            write("C/other", "module E {}");
            write("C/module.modulemap", map);
            assert!(build().is_err(), "{map}");
        }
        fs::remove_file(path("C/module.modulemap")).unwrap();
        assert!(build().is_err());
        // Clang reads a header that has a NUL.
        write("C/module.modulemap", "module C [system] { header \"shim.h\" }");
        for (text, word) in [("int a;\0\n#include \"../outer.h\"\n", "outer.h"), ("\0#include\0\"../outer.h\"\n", "outer.h"), ("\0int a = __COUNTER__ + sizeof(__TIME__);", "__TIME__")] {
            write("C/shim.h", text);
            assert!(build().err().unwrap_or_default().contains(word), "{text:?}");
        }
        for (name, text) in [("C/shim.h", "int a;\0\n"), ("D/include/d.o", "\u{7f}ELF\0\n#include \"../../outer.h\"\n__TIME__")] {
            write(name, text);
            build().unwrap();
        }
    }

    /// A link that moves from one file of the key to another.
    #[test]
    fn where_links_lead_is_in_the_key() {
        use std::os::unix::fs::symlink;
        let dir = PrivateDir::new("swift-links").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let path = |name: &str| root.join(name);
        for (name, text) in [
            ("t/usr/bin/swift-frontend", ""),
            ("t/usr/one.modulemap", "module T {}"),
            ("t/usr/two.modulemap", "module T {}"),
            ("sdk/SDKSettings.json", ""),
            ("main.swift", ""),
            ("C/module.modulemap", "module C [system] { header \"shim.h\" }"),
            ("C/shim.h", "#include \"../config.h\"\n"),
            ("C/one.h", "#define N 1"),
            ("C/two.h", "#define N 2"),
            ("I/one/module.modulemap", "module I [system] { header \"i.h\" }"),
            ("I/one/i.h", "#define I 1"),
            ("I/two/module.modulemap", "module I [system] { header \"i.h\" }"),
            ("I/two/i.h", "#define I 2"),
        ] {
            fs::create_dir_all(path(name).parent().unwrap()).unwrap();
            fs::write(path(name), text).unwrap();
        }
        let shim = Shim {
            mirror: Mirror::of(&path("m/usr/bin/swift-frontend")).unwrap(),
            real: path("t/usr/bin/swift-frontend"),
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let r = root.display();
        let args = format!(
            "{HEAD} {r}/main.swift -module-name test -target arm64-apple-macosx14.0 -sdk {r}/sdk -O -o main.o -Xcc -I -Xcc {r}/I \
             -Xcc -fmodule-map-file={r}/C/module.modulemap -Xcc -fmodule-map-file={r}/map/module.modulemap -Xcc -fmodule-map-file={r}/t.modulemap"
        );
        let build = || Key::prepare(&mut read(&args).unwrap(), &shim, false).unwrap().hex;
        let links = [("config.h", "C/one.h", "C/two.h"), ("map", "I/one", "I/two"), ("t.modulemap", "t/usr/one.modulemap", "t/usr/two.modulemap")];
        for (link, one, _) in links {
            symlink(path(one), path(link)).unwrap();
        }
        let initial = build();
        for (link, one, two) in links {
            for (to, same) in [(two, false), (one, true)] {
                fs::remove_file(path(link)).unwrap();
                symlink(path(to), path(link)).unwrap();
                assert_eq!(initial == build(), same, "{link} to {to}");
            }
        }
        // Clang takes what a header or a map names from where the link is.
        let why = || Key::prepare(&mut read(&args).unwrap(), &shim, false).err().unwrap_or_default();
        for (name, text, plain) in [
            ("C/one.h", "#include \"values.h\"\n", "#include <values.h>\n"),
            ("C/one.h", "#include VALUES\n", "#define VALUES 1\n"),
            ("t/usr/one.modulemap", "module T [system] { header \"t.h\" }", "module T [system] { header \"ROOT/C/two.h\" }"),
        ] {
            fs::write(path(name), text).unwrap();
            assert!(why().contains("link"), "{text}: {}", why());
            fs::write(path(name), plain.replace("ROOT", root.to_str().unwrap())).unwrap();
            assert_eq!(why(), "", "{plain}");
        }
        fs::write(path("C/extern.modulemap"), "module E [system] { header \"one.h\" }").unwrap();
        symlink(path("C/extern.modulemap"), path("extern.modulemap")).unwrap();
        for (map, known) in [("extern.modulemap", true), ("../extern.modulemap", false)] {
            fs::write(path("C/module.modulemap"), format!("module C {{ header \"two.h\" }} extern module E \"{map}\"")).unwrap();
            assert_eq!(why().is_empty(), known, "{map}: {}", why());
        }
        // The headers of a directory that is a link are next to each other.
        fs::write(path("C/module.modulemap"), "module C [system] { header \"two.h\" umbrella \"../map\" header \"../map/i.h\" }").unwrap();
        fs::write(path("I/one/i.h"), "#include \"more.h\"\n").unwrap();
        assert_eq!(why(), "");
    }

    #[test]
    fn linux_implicit_search_tracks_shadowing_and_absent_plugins() {
        let dir = PrivateDir::new("swift-search").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let path = |name: &str| root.join(name);
        for name in ["bin/swift-frontend", "lib/swift/linux/Swift.swiftmodule", "include/a.h", "main.swift"] {
            fs::create_dir_all(path(name).parent().unwrap()).unwrap();
            fs::write(path(name), "one").unwrap();
        }
        let shim = Shim {
            mirror: Mirror::of(&path("m/usr/bin/swift-frontend")).unwrap(),
            real: path("bin/swift-frontend"),
            settings: settings(false),
            explain: false,
            env: Vec::new(),
        };
        let build = |more: &str| {
            let r = root.display();
            let args = format!(
                "{HEAD} {r}/main.swift -module-name test -target aarch64-unknown-linux-gnu -O -o main.o -I {r}/early \
                 -Xcc -I{r}/include -plugin-path {r}/plugins {more}"
            );
            let mut order = read(&args).map_err(|why| why.unwrap_or_default())?;
            order.host = vec![path("host/include")];
            Key::prepare(&mut order, &shim, false)
        };
        let absent = build("").unwrap();
        // Clang's own search of the host is in no argument, nor in what the
        // frontend says it read.
        for text in ["int host(void);", "int host(int);"] {
            let before = build("").unwrap();
            fs::create_dir_all(path("host/include/sys")).unwrap();
            fs::write(path("host/include/sys/h.h"), text).unwrap();
            assert_ne!(before.hex, build("").unwrap().hex);
        }
        fs::remove_dir_all(path("host")).unwrap();
        assert_eq!(absent.hex, build("").unwrap().hex);
        let before = build("").unwrap();
        let pic = build("-Xcc -fPIC").unwrap();
        assert_ne!(before.hex, pic.hex);
        let debug = build("-Xcc -fPIC -Xcc -g").unwrap();
        assert_ne!(debug.hex, pic.hex);
        assert!(build("-Xcc -fPIC-custom").is_err());
        fs::write(path("include/a.h"), "two").unwrap();
        let edited = build("").unwrap();
        assert_ne!(before.hex, edited.hex);
        fs::create_dir(path("early")).unwrap();
        fs::write(path("early/a.h"), "two").unwrap();
        assert_ne!(edited.hex, build("").unwrap().hex);
        assert!(build("-Xcc -include -Xcc other.h").is_err());
        assert!(build("-Xcc @options").is_err());
        let products = path("Products/Release-linux-aarch64");
        fs::create_dir_all(&products).unwrap();
        let args = format!("-I {}", products.display());
        let products_key = build(&args).unwrap();
        let object = products.join("Other.o");
        fs::write(&object, "not a module").unwrap();
        assert_eq!(build(&args).unwrap().hex, products_key.hex);
        fs::write(path(OWN_DEPS), format!("main.o : {}\n", object.display())).unwrap();
        let order = read(&format!("{HEAD} main.swift -target aarch64-unknown-linux-gnu -O -o main.o {args}")).unwrap();
        // Compare with the same search list when checking the dependency.
        let mut order = order;
        order.host = vec![path("host/include")];
        order.search.insert(0, path("early"));
        order.search.insert(1, path("include"));
        assert!(products_key.check(&order, &root).unwrap_err().contains("Other.o"));
        // A search path can include private headers that are not read.
        fs::write(path("include/paste.h"), "#define JOIN(a,b) a ## b\n").unwrap();
        let pasting = build(&args).unwrap();
        for (name, cacheable) in [("a.h", true), ("paste.h", false)] {
            fs::write(path(OWN_DEPS), format!("main.o : {}/include/{name}\n", root.display())).unwrap();
            assert_eq!(pasting.check(&order, &root).is_ok(), cacheable, "{name}");
        }
        fs::remove_file(path("include/paste.h")).unwrap();
        fs::write(products.join("Other.swiftmodule"), "module").unwrap();
        assert_ne!(build(&args).unwrap().hex, products_key.hex);
        fs::create_dir(path("plugins")).unwrap();
        assert!(build("").is_err());
    }

    #[test]
    fn what_stays_out_of_the_store() {
        let explicit = "-disable-implicit-swift-modules -Xcc -fno-implicit-modules -Xcc -fno-implicit-module-maps";
        let dir = PrivateDir::new("swift-test").unwrap();
        let map = dir.path().join("modules.json");
        fs::write(&map, r#"[{"moduleName": "A", "modulePath": "/b/A.swiftmodule", "isFramework": false}]"#).unwrap();
        let explicit = format!("{explicit} -explicit-swift-module-map-file {}", map.display());
        let order = |more: &str| read(&format!("{HEAD} a.swift {TAIL} -emit-dependencies-path a.d -o a.o {more}")).unwrap();
        for more in ["-I lib", "-F lib", "-Xcc -Ilib", "-import-objc-header b.h", "-index-store-path i"] {
            assert!(order(more).no_store.is_some(), "{more}");
        }
        // With every module named, the directories are not searched; the files
        // of the map are in the key.
        for more in ["-I lib", "-F lib", "-Xcc -Ilib"] {
            let order = order(&format!("{explicit} {more}"));
            assert!(order.no_store.is_none() && order.names.contains(&"/b/A.swiftmodule".into()), "{order:?}");
        }
        assert!(order(&format!("{explicit} -import-objc-header b.h")).no_store.is_some());
        // A header that Clang reads on its own is in no module.
        for more in [
            "-Xcc -include -Xcc /s/Shim.h", "-Xcc -include/s/Shim.h", "-Xcc --include=/s/Shim.h", "-Xcc -imacros -Xcc /s/Shim.h", "-Xcc --imacros=/s/Shim.h",
            "-Xcc -include-pch -Xcc /s/Shim.pch", "-Xcc -Xclang -Xcc -include-pch", "-Xcc -Wp,-include,/s/Shim.h",
        ] {
            assert!(order(&format!("{explicit} {more}")).no_store.is_some(), "{more}");
        }
        assert!(order(&format!("{explicit} -Xcc -DNAME=include -Xcc -fmodule-file=A=/b/A.pcm")).no_store.is_none());
        // One file for each of two primary files: Forge cannot ask for them.
        let two = read(&format!("{HEAD} -primary-file a.swift -primary-file b.swift {TAIL} -o a.o -o b.o")).unwrap();
        assert!(!two.ask_dependencies && two.no_store.is_some());
        let one = read(&format!("{HEAD} -primary-file a.swift b.swift {TAIL} -o a.o")).unwrap();
        assert!(one.ask_dependencies && one.no_store.is_none());
        let command = one.command(None, dir.path()).unwrap();
        assert_eq!(command[command.len() - 2..], ["-emit-dependencies-path".to_string(), dir.path().join(OWN_DEPS).to_string_lossy().into()]);
    }

    #[test]
    fn files_that_options_and_maps_name() {
        let names = |value: &str, file: &str| files_in(value).contains(&file.into());
        assert!(names("-fmodule-file=/b/A.pcm", "/b/A.pcm") && names("-fmodule-file=A=/b/A.pcm", "/b/A.pcm") && names("-fmodule-file=A=/b/x=y.pcm", "/b/x=y.pcm"));
        assert!(names("/b/plugin#/b/server", "/b/server") && names("/b/plugin#/b/server", "/b/plugin"));
        let map = r#"[{"moduleName": "A", "modulePath": "b/A.swiftmodule", "docPath": ""},
            {"moduleName": "C", "clangModulePath": "/b/C.pcm", "clangModuleMapPath": "c/module.modulemap", "headerPaths": ["c/c.h"], "other": "/d"}]"#;
        let mut paths = Vec::new();
        paths_of(&serde_json::from_str(map).unwrap(), false, &mut paths);
        paths.sort_unstable();
        assert_eq!(paths, ["/b/C.pcm", "/d", "b/A.swiftmodule", "c/c.h", "c/module.modulemap"].map(PathBuf::from));
    }

    /// The modules a command names are in its key by content, whichever way it
    /// names them, and one that is not there leaves it without a key.
    #[test]
    fn modules_are_in_the_key_by_content() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let root = dir.path().canonicalize().unwrap();
        for (file, text) in [("t/usr/bin/swift-frontend", "frontend"), ("sdk/SDKSettings.json", "{}"), ("a.swift", ""), ("A.swiftmodule", "1"), ("B.pcm", "1")] {
            fs::create_dir_all(root.join(file).parent().unwrap()).unwrap();
            fs::write(root.join(file), text).unwrap();
        }
        // From the working directory, as a build with relative paths has them.
        let up = "../".repeat(std::env::current_dir().unwrap().components().count() - 1);
        let here = format!("{up}{}", root.strip_prefix("/").unwrap().display());
        fs::write(root.join("map.json"), format!(r#"[{{"moduleName": "A", "modulePath": "{here}/A.swiftmodule"}}]"#)).unwrap();
        let explicit = "-disable-implicit-swift-modules -Xcc -fno-implicit-modules -Xcc -fno-implicit-module-maps";
        let line = format!(
            "{HEAD} {here}/a.swift -module-name m -target arm64-apple-macosx14.0 -sdk {here}/sdk -O -o a.o {explicit} -explicit-swift-module-map-file {here}/map.json -Xcc -fmodule-file=B={here}/B.pcm"
        );
        let shim = Shim { mirror: Mirror::of(&root.join("m/usr/bin/swift-frontend")).unwrap(), real: root.join("t/usr/bin/swift-frontend"), settings: settings(false), explain: false, env: Vec::new() };
        let key = || Key::prepare(&mut read(&line).unwrap(), &shim, false).map(|key| key.hex);
        let first = key().unwrap();
        assert_eq!(key().unwrap(), first);
        for module in ["A.swiftmodule", "B.pcm"] {
            fs::write(root.join(module), "2").unwrap();
            assert_ne!(key().unwrap(), first, "{module}");
            fs::write(root.join(module), "1").unwrap();
            assert_eq!(key().unwrap(), first);
        }
        fs::remove_file(root.join("A.swiftmodule")).unwrap();
        assert!(key().unwrap_err().contains("A.swiftmodule, which is not there"));
    }

    #[test]
    fn headers_of_a_compiled_module() {
        // Blobs of LLVM's bitstream: each starts on 4 bytes.
        let pcm = b"CPCH....top.h\0\0\0sub/deep.hpp/s/inc/abs.h....xouter.h";
        for name in ["top.h", "sub/deep.hpp", "/s/inc/abs.h"] {
            assert!(made_from(pcm, name.as_bytes()), "{name}");
        }
        for name in ["", "op.h", "deep.hpp", "sub/deep.h", "outer.h", "inner.h"] {
            assert!(!made_from(pcm, name.as_bytes()), "{name}");
        }
        let names = |path: &str, map: &str| names_in_module(Path::new(path), Path::new(map)).into_iter().map(|n| String::from_utf8(n.to_vec()).unwrap()).collect::<Vec<_>>();
        assert_eq!(names("/s/inc/sub/deep.h", "/s/inc/module.modulemap"), ["/s/inc/sub/deep.h", "sub/deep.h", "inc/sub/deep.h"]);
        assert_eq!(names("/F.framework/Headers/F.h", "/F.framework/Modules/module.modulemap"), ["/F.framework/Headers/F.h", "Headers/F.h"]);
    }

    #[test]
    fn what_swiftc_compiles() {
        for more in ["-g", "-gline-tables-only", "-Xllvm -some-option", "-enable-experimental-feature Embedded", "-target arm64-apple-ios17.0"] {
            assert!(read(&format!("{HEAD} a.swift {TAIL} -o a.o {more}")).unwrap().no_forge.is_some(), "{more}");
        }
        // SwiftPM's own -g gives way to line tables.
        let line = format!("{HEAD} a.swift {TAIL} -o a.o -g -debug-info-format=dwarf -dwarf-version=4");
        let order = Order::read(line.split_whitespace().map(String::from).collect(), &settings(true)).unwrap();
        assert!(order.no_forge.is_none(), "{order:?}");
        assert!(order.key.contains(&"-g".to_string()));
    }

    #[test]
    fn only_implicit_package_debug_info_is_reduced_for_ir() {
        let line = format!("{HEAD} a.swift {TAIL} -o a.o -g -debug-info-format=dwarf -Xcc -g");
        let dir = PrivateDir::new("swift-test").unwrap();
        let ir = [dir.path().join("0.ll")];
        for implicit in [true, false] {
            let order = Order::read(line.split_whitespace().map(String::from).collect(), &settings(implicit)).unwrap();
            let command = order.command(Some(&ir), dir.path()).unwrap();
            assert_eq!(command[order.args.len() - 4], if implicit { "-gline-tables-only" } else { "-g" });
            assert_eq!(command[order.args.len() - 1], "-g");
            let native = order.command(None, dir.path()).unwrap();
            assert_eq!(native[..order.args.len()], order.args);
            assert_eq!(order.no_forge.is_none(), implicit);
        }
    }

    #[test]
    fn linux_swiftpm_release_ir_uses_the_installed_frontend_for_line_tables() {
        let dir = PrivateDir::new("linux-swift-ir").unwrap();
        let prefix = dir.path();
        let frontend = prefix.join("bin/swift-frontend");
        let ir = [prefix.join("a.ll"), prefix.join("b.ll")];
        let installed = prefix.join("lib/swift/linux");
        fs::create_dir_all(&installed).unwrap();
        let line = format!("{HEAD} a.swift b.swift -target aarch64-unknown-linux-gnu -O -g -Xcc -g -num-threads 2 -o a.o -o b.o");
        for (explicit, system) in [(true, true), (false, true), (false, false)] {
            let order = Order::read(line.split_whitespace().map(String::from).collect(), &settings(!explicit)).unwrap();
            let real = if system { &frontend } else { Path::new("/other/bin/swift-frontend") };
            let args = order.ir_command(real, &ir, prefix).unwrap();
            let count = |arg: &str| args.iter().filter(|v| *v == arg).count();
            let tuned = !explicit && system;
            assert_eq!(count("-gline-tables-only"), usize::from(tuned));
            assert_eq!(count("-g"), 2 - usize::from(tuned));
            assert_eq!(count("-sil-inline-overall-caller-block-limit=128"), usize::from(tuned));
            assert_eq!(count("-swiftmergefunc-threshold=8"), 0);
            assert_eq!(order.command(None, prefix).unwrap()[..order.args.len()], order.args);
        }
    }

    #[test]
    fn apple_only_budgets_large_sil_callers_for_release_wmo_ir() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let real = Path::new("/tools/XcodeDefault.xctoolchain/usr/bin/swift-frontend");
        let ir = [dir.path().join("a.ll"), dir.path().join("b.ll")];
        let tuned = |frontend: &Path, sources: &str, flags: &str, implicit| {
            let line = format!("{HEAD} {sources} {flags} -g -num-threads 2 -o a.o -o b.o");
            let order = Order::read(line.split_whitespace().map(String::from).collect(), &settings(implicit)).unwrap();
            let command = order.ir_command(frontend, &ir, dir.path()).unwrap();
            let ordinary = order.command(None, dir.path()).unwrap();
            assert_eq!(ordinary[..order.args.len()], order.args);
            let limit = command.windows(2).any(|p| p[0] == "-Xllvm" && p[1] == "-sil-inline-overall-caller-block-limit=128");
            let merged = command.windows(2).any(|p| p[0] == "-Xllvm" && p[1] == "-swiftmergefunc-threshold=8");
            assert_eq!(limit, merged);
            limit
        };
        let sources = "a.swift b.swift";
        assert!(tuned(real, sources, TAIL, true));
        assert!(!tuned(real, sources, TAIL, false));
        assert!(!tuned(real, sources, &format!("{TAIL} -Xllvm -swiftmergefunc-threshold=55"), true));
        assert!(!tuned(real, "-primary-file a.swift -primary-file b.swift", TAIL, true));
        assert!(!tuned(real, sources, &TAIL.replace("-O", "-Osize"), true));
        assert!(!tuned(real, sources, &TAIL.replace("-O", "-Ounchecked"), true));
        assert!(!tuned(real, sources, &TAIL.replace("arm64-apple-macosx14.0", "aarch64-unknown-linux-gnu"), true));
        assert!(!tuned(Path::new("/usr/bin/swift-frontend"), sources, TAIL, true));
    }

    #[test]
    fn scratch_object_keys_keep_the_filename_and_every_non_object_output() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let base = dir.path();
        let first = base.join("TemporaryDirectory.x4zy2A");
        let second = base.join("TemporaryDirectory.87bC03");
        for triple in ["arm64-apple-macosx14.0", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let build = |dir: &Path, name: &str, extra: &str| {
                let args = format!("{HEAD} a.swift -module-name M -O -target {triple} -num-threads 1 {extra} -o");
                let mut args = args.split_whitespace().map(String::from).collect::<Vec<_>>();
                args.push(dir.join(name).display().to_string());
                Order::read_in(args, &Settings { driver_link: true, ..settings(false) }, base).unwrap()
            };
            let one = build(&first, "a-1.o", "");
            assert_eq!(one.key, build(&second, "a-1.o", "").key);
            assert_ne!(one.key, build(&second, "b-1.o", "").key);
            let named = |args| Order::read_in(args, &settings(false), base).unwrap().key;
            assert_ne!(named(one.args.clone()), named(build(&second, "a-1.o", "").args));
            for flag in ["-emit-dependencies-path a.d", "-g", "-gline-tables-only"] {
                assert_ne!(build(&first, "a-1.o", flag).key, build(&second, "a-1.o", flag).key);
            }
            for path in [base.join("Regular"), base.join("TemporaryDirectory.abc"), first.join("TemporaryDirectory.87bC03")] {
                assert_ne!(one.key, build(&path, "a-1.o", "").key);
            }
            assert_ne!(build(&first, "a.bc", "").key, build(&second, "a.bc", "").key);
        }
    }

    #[test]
    fn only_driver_scratch_objects_ignore_the_random_directory_in_the_key() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let base = dir.path();
        let build = |path: &Path, flags: &str, list: bool| {
            fs::create_dir_all(path).unwrap();
            let map = path.join("supplementaryOutputs-1");
            fs::write(&map, r#"{"a.swift":{}}"#).unwrap();
            let mut args =
                format!("{HEAD} a.swift b.swift {TAIL} {flags} -supplementary-output-file-map").split_whitespace().map(String::from).collect::<Vec<_>>();
            args.push(map.display().to_string());
            let obj = |name| path.join(name).display().to_string();
            if list {
                fs::write(path.join("objects"), format!("{}\n{}\n", obj("a-1.o"), obj("b-1.o"))).unwrap();
                args.extend(["-output-filelist".into(), obj("objects")]);
            } else {
                args.extend(["-o".into(), obj("a-1.o"), "-o".into(), obj("b-1.o")]);
            }
            Order::read_in(args, &Settings { driver_link: true, ..settings(false) }, base).unwrap()
        };
        let a = base.join("TemporaryDirectory.01avZ1");
        let b = base.join("TemporaryDirectory.as4R52");
        for list in [false, true] {
            let one = build(&a, "", list);
            let two = build(&b, "", list);
            assert_ne!(one.objects, two.objects);
            assert_eq!(one.key, two.key);
            for flag in ["-g", "-emit-dependencies-path a.d"] {
                assert_ne!(build(&a, flag, list).key, build(&b, flag, list).key);
            }
            assert_ne!(build(&base.join("one"), "", list).key, build(&base.join("two"), "", list).key);
        }
    }

    #[test]
    fn files_that_list_others() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let file = |name: &str, text: &str| {
            let path = dir.path().join(name);
            fs::write(&path, text).unwrap();
            path.to_str().unwrap().to_string()
        };
        let sources = file("sources", "/s/a.swift\n/s/b c.swift\n");
        let objects = file("objects", "/o/a.o\n/o/b c.o\n");
        let outputs = file("outputs", r#"{"/s/a.swift": {"object": "/o/a.o", "diagnostics": "/o/a.dia", "dependencies": "/o/a.d"}, "/s/b c.swift": {"diagnostics": "/o/b.dia"}}"#);
        let line = format!("-c {TAIL} -num-threads 2 -filelist {sources} -primary-filelist {sources} -output-filelist {objects} -supplementary-output-file-map {outputs}");
        let response = file("response", &line.split(' ').map(quoted).collect::<String>());
        let mut order = Order::read(vec!["-frontend".into(), format!("@{response}")], &settings(false)).unwrap();
        assert!(order.response && order.no_store.is_none());
        assert_eq!(order.objects, ["/o/a.o", "/o/b c.o"]);
        assert_eq!(order.dependencies, ["/o/a.d"]);
        assert_eq!(order.others.len(), 3);
        assert!(order.names.contains(&"/s/b c.swift".into()));
        // The lists are in the key with what they say: the driver names them
        // anew each time.
        assert!(order.key.iter().any(|k| k.contains("/s/a.swift")) && !order.key.iter().any(|k| [&sources, &objects, &outputs].contains(&k)));
        // A command this long stays a response file, with another list.
        let command = order.command(Some(&["/t/0.ll".into(), "/t/1.ll".into()]), dir.path()).unwrap();
        assert_eq!(command.len(), 2);
        let words = with_responses(command).unwrap();
        assert_eq!(words[1], "-emit-ir");
        let list = &words[words.iter().position(|w| w == "-output-filelist").unwrap() + 1];
        assert_eq!(fs::read_to_string(list).unwrap(), "/t/0.ll\n/t/1.ll\n");
        // A native retry must not use a public path through either list.
        let private = PrivateDir::new("swift-test").unwrap();
        let paths = order.stage(private.path()).unwrap();
        let words = with_responses(order.command(None, private.path()).unwrap()).unwrap();
        let option = |flag: &str| &words[words.iter().position(|w| w == flag).unwrap() + 1];
        let list = fs::read_to_string(option("-output-filelist")).unwrap();
        assert_eq!(list.lines().map(PathBuf::from).collect::<Vec<_>>(), paths[..2]);
        let map = file_map(&fs::read_to_string(option("-supplementary-output-file-map")).unwrap()).unwrap();
        assert_eq!(Path::new(&map["/s/a.swift"]["object"]), paths[0]);
        assert!(map.values().flat_map(|row| row.values()).all(|name| paths.contains(&PathBuf::from(name))));
        assert_eq!(order.dependencies[0], map["/s/a.swift"]["dependencies"]);
        // A kind of file of a later swiftc.
        let newer = file("newer", r#"{"/s/a.swift": {"hologram": "/o/a.h"}}"#);
        let Err(Some(why)) = read(&format!("{HEAD} a.swift {TAIL} -o a.o -supplementary-output-file-map {newer}")) else { panic!("accepted") };
        assert!(why.contains("hologram"), "{why}");
        // Reordered YAML supplementary maps from Swift 6.0 must hash identically.
        let yaml_a = file(
            "yaml_a",
            "\"/s/a.swift\":\n  object: \"/o/a.o\"\n  diagnostics: \"/o/a.dia\"\n  dependencies: \"/o/a.d\"\n\"/s/b c.swift\":\n  diagnostics: \"/o/b.dia\"\n",
        );
        let yaml_b = file(
            "yaml_b",
            "\"/s/b c.swift\":\n  diagnostics: \"/o/b.dia\"\n\"/s/a.swift\":\n  dependencies: \"/o/a.d\"\n  object: \"/o/a.o\"\n  diagnostics: \"/o/a.dia\"\n",
        );
        let objects_yaml = file("objects_yaml", "/o/a.o\n/o/b c.o\n");
        let line_a = format!("-c {TAIL} -num-threads 2 -filelist {sources} -primary-filelist {sources} -output-filelist {objects_yaml} -supplementary-output-file-map {yaml_a}");
        let line_b = format!("-c {TAIL} -num-threads 2 -filelist {sources} -primary-filelist {sources} -output-filelist {objects_yaml} -supplementary-output-file-map {yaml_b}");
        let rsp_a = file("rsp_a", &line_a.split(' ').map(quoted).collect::<String>());
        let rsp_b = file("rsp_b", &line_b.split(' ').map(quoted).collect::<String>());
        let order_a = Order::read(vec!["-frontend".into(), format!("@{rsp_a}")], &settings(false)).unwrap();
        let order_b = Order::read(vec!["-frontend".into(), format!("@{rsp_b}")], &settings(false)).unwrap();
        assert_eq!(order_a.key, order_b.key);
        assert_eq!(order_a.key, order.key);
    }

    #[test]
    fn words_of_response_files() {
        let words = ["a b", "", "quote\"d", "back\\slash", "it's", "-DX=\"1\""];
        assert_eq!(gnu_words(&words.map(quoted).concat()).unwrap(), words);
        assert_eq!(gnu_words("a  'b c'd\\ e\n\"f\\\"g\"\t").unwrap(), ["a", "b cd e", "f\"g"]);
        assert!(gnu_words("\"open").is_none() && gnu_words("end\\").is_none());
    }

    #[test]
    fn dependency_files_name_the_objects() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let (file, ir) = (dir.path().join("m.d"), dir.path().join("0.ll"));
        let other = "/o/m.swiftmodule : /s/a.swift /s/0.ll\n";
        fs::write(&file, format!("{} : /s/a.swift\n{other}", ir.display())).unwrap();
        rename_targets(&file, std::slice::from_ref(&ir), &["/o/a $b#.o".into()]).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), format!("/o/a\\ $$b\\#.o : /s/a.swift\n{other}"));
    }

    /// What was read and is in no key keeps the objects out of the store.
    #[test]
    fn files_read_that_the_key_has_not() {
        let dir = PrivateDir::new("swift-test").unwrap();
        let path = |name: &str| dir.path().canonicalize().unwrap().join(name);
        for name in ["a.swift", "hidden.swiftmodule", "m.h", "inner.h", "module.modulemap"] {
            fs::write(path(name), name).unwrap();
        }
        fs::write(path("m.pcm"), b"CPCHm.h\0").unwrap();
        let says = |deps: &str| {
            let list = path("a.d");
            fs::write(&list, format!("a.o : {deps}\n")).unwrap();
            let order = Order { dependencies: vec![list.to_string_lossy().into()], clang_modules: vec![(path("m.pcm"), path("module.modulemap"))], ..Order::default() };
            let files = ["a.swift", "m.pcm", "module.modulemap"].map(|name| (path(name), stamp(&path(name)))).into();
            let key = Key {
                hex: String::new(),
                salt: String::new(),
                cwd: path(""),
                files,
                roots: vec!["/sdk".into()],
                headers: None,
                absent_plugins: Vec::new(),
                resources: BTreeMap::new(),
            };
            (key.check(&order, dir.path()), key, order)
        };
        let source = path("a.swift").display().to_string();
        assert!(says(&format!("{source} /sdk/Swift.swiftmodule {}", path("m.h").display())).0.is_ok());
        for hidden in ["hidden.swiftmodule", "inner.h"] {
            let why = says(&format!("{source} {} {}", path("m.h").display(), path(hidden).display())).0.unwrap_err();
            assert!(why.contains(hidden), "{why}");
        }
        // The source was saved again during the compilation.
        let (_, key, order) = says(&source);
        fs::write(path("a.swift"), "other text").unwrap();
        assert!(key.check(&order, dir.path()).unwrap_err().contains("changed while it compiled"));
    }
}
