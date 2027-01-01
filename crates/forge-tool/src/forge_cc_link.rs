//! Reuse a single, diagnostic-free Apple Clang link command. Plain links
//! can run the validated command immediately. The linker itself always
//! opens every input and performs all library searches again. No linked
//! image, map, archive selection or symbol decision is cached here.

use super::driver::{self, Launch};
use super::lto::{Meaning, darwin_option};
use crate::hash::Hasher;
use crate::native_cache::{self, XCODE_SELECTORS, binary_content_hash, hash_metadata};
use crate::store::Store;
use std::env;
use std::fs;
use std::io::{Read as _, Write as _};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

#[cfg(target_os = "macos")]
#[path = "forge_cc_apple_tapi.rs"]
mod tapi;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Plain,
    Reference,
    Final,
}

pub(super) struct Plan {
    // Includes argv[0], just as the LTO option and bitcode checks expect.
    pub(super) argv: Vec<String>,
    replay: Option<PathBuf>,
    phase: Phase,
    cached: bool,
}

impl Plan {
    pub(super) fn run(&self, launch: &Launch<'_>) -> Option<Output> {
        let linker = self.replay.as_ref()?;
        if driver::ended() { return None; }
        let mut cmd = Command::new(linker);
        if linker.ends_with("rust-lld") {
            // Keep the diagnostic prefix that the requested alias uses.
            cmd.arg0(&self.argv[0]).args(["-flavor", "darwin"]);
        }
        cmd.args(&self.argv[1..]);
        let out = cmd.env(launch.under, launch.compiler).stdin(Stdio::null()).output().ok()?;
        // Clang adds its own error and exit status on a failed link.
        // Leave those diagnostics to the original invocation.
        if !out.status.success() {
            return None;
        }
        let phase = match self.phase {
            Phase::Plain => "plain",
            Phase::Reference => "reference",
            Phase::Final => "final",
        };
        let source = if self.cached { "cached" } else { "fresh" };
        launch.say(&format!(
            "{source} {phase} link plan: {}",
            cmd.get_program().display()
        ));
        Some(out)
    }
}

pub(super) fn plain(launch: &Launch<'_>, args: &[String]) -> Option<i32> {
    #[cfg(target_os = "macos")]
    let mut candidate = None;
    let plan = prepare_during(launch, args, Phase::Plain, |_bin| {
        #[cfg(target_os = "macos")]
        { candidate = tapi::project(args, _bin); }
    })?;
    #[cfg(target_os = "macos")]
    let out = if let Some(mut view) = candidate && let Some(argv) = view.bind(&plan.argv) {
        let projected = Plan { argv, ..plan };
        let out = projected.run(launch)?;
        if !view.unchanged() || !out.stderr.is_empty() || !out.stdout.is_empty() {
            return None;
        }
        launch.say("omitted expired SDK compatibility directives and unreferenced Swift exports");
        out
    } else {
        plan.run(launch)?
    };
    #[cfg(not(target_os = "macos"))]
    let out = plan.run(launch)?;
    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    Some(0)
}

// Response files have already been expanded by the driver. Keep the
// distinction between every literal and every slot, including .o vs .a
// and the position of each one relative to libraries and frameworks.
struct Shape<'a> {
    inputs: Vec<&'a str>,
    output: &'a str,
    map: Option<&'a str>,
    lld: Option<&'a str>,
}

fn output_path(value: &str) -> Option<&str> {
    if value.is_empty() || value.starts_with(['-', '@']) {
        return None;
    }
    match fs::symlink_metadata(value) {
        Ok(md) if md.is_file() => Some(value),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(value),
        _ => None,
    }
}

fn object(path: &str) -> Option<&'static str> {
    if !Path::new(path).is_file() {
        return None;
    }
    let mut magic = [0; 8];
    fs::File::open(path).ok()?.read_exact(&mut magic).ok()?;
    match Path::new(path).extension()?.to_str()? {
        "o" if magic.starts_with(b"\xcf\xfa\xed\xfe") => Some("object"),
        "a" if &magic == b"!<arch>\n" => Some("archive"),
        _ => None,
    }
}

fn forwarded(flag: &str, value: Option<&str>, h: &mut Hasher) -> Option<()> {
    match (flag, value) {
        ("-dead_strip" | "-dead_strip_dylibs" | "-no_warn_duplicate_libraries" | "-headerpad_max_install_names", None) => {}
        ("-u" | "-rpath" | "-install_name" | "-current_version" | "-compatibility_version", Some(_)) => {}
        ("-exported_symbols_list" | "-unexported_symbols_list", Some(file)) if Path::new(file).is_file() => {
            h.field(fs::read(file).ok()?);
        }
        _ => return None,
    }
    Some(())
}

impl<'a> Shape<'a> {
    fn read(args: &'a [String], h: &mut Hasher) -> Option<Self> {
        let (mut output, mut map, mut lld) = (None, None, None);
        let mut inputs = vec![];
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            if !arg.starts_with(['-', '@']) {
                h.field(object(arg)?);
                inputs.push(arg);
                continue;
            }
            if arg == "-o" && output.is_none() {
                h.field("output");
                output = Some(output_path(args.next()?)?);
                continue;
            }
            if let Some(path) = arg.strip_prefix("-Wl,-map,").filter(|p| !p.contains(',')) {
                if map.replace(output_path(path)?).is_some() { return None; }
                h.field("map");
                continue;
            }
            h.field("flag");
            h.field(arg);
            match arg {
                "-Xlinker" => {
                    let flag = args.next()?;
                    h.field(flag);
                    if flag == "-map" {
                        if args.next()? != "-Xlinker" || map.replace(output_path(args.next()?)?).is_some() { return None; }
                    } else if forwarded(flag, None, h).is_none() {
                        if args.next()? != "-Xlinker" { return None; }
                        let value = args.next()?;
                        forwarded(flag, Some(value), h)?;
                        h.field(value);
                    }
                }
                "-target" | "-arch" | "-isysroot" | "--sysroot" | "-L" | "-F" | "-l" | "-framework" | "-weak_framework" => {
                    h.field(args.next()?);
                }
                "-dynamiclib" | "-shared" | "-pie" | "-dead_strip" | "-pthread" | "-stdlib=libc++" | "-fobjc-arc"
                | "-std=c11" | "-std=c17" | "-std=c23" | "-std=c++17" | "-std=c++20" | "-std=c++23"
                | "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Oz" => {}
                _ if arg.starts_with("-Wl,") => {
                    let mut parts = arg[4..].split(',');
                    forwarded(parts.next()?, parts.next(), h)?;
                    if parts.next().is_some() { return None; }
                }
                _ if arg.starts_with("--ld-path=") && lld.is_none() => lld = arg.strip_prefix("--ld-path="),
                _ if ["-L", "-F", "-l", "-mmacosx-version-min=", "--target=", "--sysroot="].iter().any(|p| arg.starts_with(p))
                    && !arg.starts_with("-lazy") && !arg.starts_with("-load") && !arg.starts_with("-link") => {}
                _ => return None,
            }
        }
        if inputs.is_empty() { return None; }
        Some(Self { inputs, output: output_path(output.unwrap_or("a.out"))?, map, lld })
    }
}

#[cfg(target_os = "macos")]
pub(super) fn default_sdk(bin: &Path) -> Option<PathBuf> {
    let tools = bin.parent()?.parent()?;
    Some(if tools == Path::new(CLT) {
        tools.join("SDKs/MacOSX.sdk")
    } else {
        tools.parent()?.parent()?.join("Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
    })
}

const CLT: &str = "/Library/Developer/CommandLineTools";

// Follow libxcselect's precedence, but key every selector, even those
// shadowed by DEVELOPER_DIR or a higher-priority xcode-select link.
fn developer_dir(mut selected: Option<PathBuf>, selectors: [&Path; 4], h: &mut Hasher) -> Option<PathBuf> {
    h.field("DEVELOPER_DIR");
    h.field([u8::from(selected.is_some())]);
    if let Some(dir) = &selected {
        h.field(dir.as_os_str().as_encoded_bytes());
    }
    for path in selectors {
        h.field(path.as_os_str().as_encoded_bytes());
        let dir = match fs::symlink_metadata(path) {
            Ok(md) if md.is_symlink() => {
                let target = fs::read_link(path).ok()?;
                h.field("link");
                h.field(target.as_os_str().as_encoded_bytes());
                path.parent()?.join(target)
            }
            Ok(md) if md.is_file() => {
                let contents = fs::read_to_string(path).ok()?;
                h.field("file");
                h.field(&contents);
                PathBuf::from(contents.trim_end_matches(['\r', '\n', '\0']))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                h.field("absent");
                continue;
            }
            _ => return None,
        };
        selected.get_or_insert(dir);
    }
    Some(selected.unwrap_or_else(|| {
        let xcode = Path::new("/Applications/Xcode.app/Contents/Developer");
        if xcode.is_dir() { xcode.to_owned() } else { PathBuf::from(CLT) }
    }))
}

// Only accept a real Apple installation or its system launcher. A wrapper
// can print a perfectly plausible -### result, then do other work at link time.
fn tools(compiler: &Path, h: &mut Hasher, system: bool) -> Option<PathBuf> {
    let bin = installation(compiler, h)?;
    for path in [compiler, &bin.join("clang")] {
        tool_identity(path, h, system)?;
    }
    Some(bin)
}

pub(super) fn installation(compiler: &Path, h: &mut Hasher) -> Option<PathBuf> {
    let name = compiler.file_name()?.to_str()?;
    if !matches!(name, "cc" | "c++" | "clang" | "clang++") { return None; }
    let clt = Path::new(CLT);
    let selected = developer_dir(env::var_os("DEVELOPER_DIR").map(PathBuf::from), XCODE_SELECTORS.map(Path::new), h)?;
    // xcode-select can point at a versioned Xcode in /Applications.
    let developer = selected.canonicalize().ok()?;
    let bin = if developer == clt {
        developer.join("usr/bin")
    } else {
        let app = developer.parent()?.parent()?;
        if !developer.ends_with("Contents/Developer") || app.parent()? != Path::new("/Applications")
            || !app.file_name()?.to_str()?.starts_with("Xcode") || app.extension()? != "app" {
            return None;
        }
        developer.join("Toolchains/XcodeDefault.xctoolchain/usr/bin")
    };
    if compiler.parent()? != Path::new("/usr/bin") && compiler.parent()? != bin { return None; }
    if bin.join(name).canonicalize().ok()? != bin.join("clang") { return None; }
    for path in [compiler, &bin.join("clang")] {
        stamp(path, h)?;
    }
    // A new default configuration or an SDK installed in place can change
    // the driver's answer even if the driver executable has not changed.
    for path in [bin.as_path(), &clt.join("SDKs"), &developer.join("Platforms/MacOSX.platform/Developer/SDKs"),
        Path::new("/System/Library/CoreServices/SystemVersion.plist"), Path::new("/usr/bin/xcrun")] {
        stamp(path, h)?;
    }
    if let Some(home) = env::var_os("HOME") {
        stamp(&Path::new(&home).join(".config/clang"), h)?;
    }
    stamp(Path::new("/etc/clang"), h)?;
    Some(bin)
}

pub(super) fn stamp(path: &Path, h: &mut Hasher) -> Option<()> {
    h.field(path.as_os_str().as_encoded_bytes());
    match fs::metadata(path) {
        Ok(md) => hash_metadata(h, &md),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => h.field("absent"),
        Err(_) => return None,
    }
    Some(())
}

// Only the selected Apple installation can reach this path. Use the same
// settled file identity as the binary digest memo plus every slice UUID.
// This avoids streaming the entire compiler during the first plain link.
// Non-system files, scripts and unsettled tools retain the full digest.
fn installed_tool(path: &Path) -> Option<String> {
    use object::macho::MachHeader64;
    use object::read::macho::{FatArch, MachHeader, MachOFatFile32, MachOFatFile64};
    use object::{BigEndian, Endianness, FileKind, ReadCache, ReadRef};
    use std::os::unix::fs::MetadataExt;
    use std::time::SystemTime;

    let start = SystemTime::now();
    let file = fs::File::open(path).ok()?;
    let md = file.metadata().ok()?;
    if !md.is_file()
        || md.uid() != 0
        || md.mode() & 0o022 != 0
        || !crate::store::settled(&md, start)
    {
        return None;
    }
    let id = crate::store::FileIdentity::from_metadata(&md)?;
    let data = ReadCache::new(&file);
    let mut h = Hasher::derive_key("forge cc installed Apple tool v1");
    h.field(path.as_os_str().as_encoded_bytes());
    hash_metadata(&mut h, &md);
    let mut include = |(offset, size): (u64, u64)| {
        if offset.checked_add(size)? > md.len() {
            return None;
        }
        let slice = data.range(offset, size);
        let header = MachHeader64::<Endianness>::parse(slice, 0).ok()?;
        let endian = header.endian().ok()?;
        if header.filetype(endian) != object::macho::MH_EXECUTE
            || header.sizeofcmds(endian) > 1024 * 1024
        {
            return None;
        }
        h.field(offset.to_le_bytes());
        h.field(size.to_le_bytes());
        h.field(header.uuid(endian, slice, 0).ok()??);
        Some(())
    };
    let kind = FileKind::parse(&data).ok()?;
    if matches!(kind, FileKind::MachOFat32 | FileKind::MachOFat64) {
        let header = data.read_at::<object::macho::FatHeader>(0).ok()?;
        if !(1..=64).contains(&header.nfat_arch.get(BigEndian)) {
            return None;
        }
    }
    match kind {
        FileKind::MachO64 => include((0, md.len()))?,
        FileKind::MachOFat32 => {
            let fat = MachOFatFile32::parse(&data).ok()?;
            for arch in fat.arches() {
                include(arch.file_range())?;
            }
        }
        FileKind::MachOFat64 => {
            let fat = MachOFatFile64::parse(&data).ok()?;
            for arch in fat.arches() {
                include(arch.file_range())?;
            }
        }
        _ => return None,
    }
    if crate::store::FileIdentity::from_file(&file)? != id
        || crate::store::FileIdentity::from_metadata(&fs::metadata(path).ok()?)? != id
    {
        return None;
    }
    Some(h.hex())
}

fn tool_identity(path: &Path, h: &mut Hasher, system: bool) -> Option<()> {
    if system && let Some(id) = installed_tool(path) {
        h.field(id);
        return Some(());
    }
    binary(path, h)
}

fn binary(path: &Path, h: &mut Hasher) -> Option<()> {
    stamp(path, h)?;
    h.field(binary_content_hash(path, &mut fs::File::open(path).ok()?)?);
    Some(())
}

pub(super) fn environment(h: &mut Hasher) -> Option<()> {
    if crate::native_objects::OPAQUE_ENV.iter().chain(&[
        "TOOLCHAINS", "xcrun_nocache", "xcrun_log", "xcrun_verbose", "DYLD_INSERT_LIBRARIES",
        "CLANG_CONFIG_FILE_USER_DIR", "CLANG_CONFIG_FILE_SYSTEM_DIR", "CCC_PRINT_PHASES", "RC_DEBUG_OPTIONS",
        "CC_PRINT_INTERNAL_STAT", "CC_PRINT_INTERNAL_STAT_FILE", "CC_PRINT_DIAGNOSTIC_OPTIONS", "CC_LOG_DIAGNOSTICS_FILE",
        "XCRUN_TOOLCHAIN", "XCRUN_SDK", "XCRUN_DEVELOPER_DIR", "XCODE_SELECT_DEVELOPER_DIR",
    ]).any(|name| env::var_os(name).is_some()) {
        return None;
    }
    h.field(env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    h.field(crate::wrapper::HOST_TARGET);
    for name in native_cache::TOOL_ENV.iter().flat_map(|names| names.iter()).chain(&[
        "PATH", "HOME", "LIBRARY_PATH", "LD_RUNPATH_SEARCH_PATHS", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
        "LD_LIBRARY_PATH", "LDFLAGS", "LANG", "LC_ALL", "LC_MESSAGES", "SOURCE_DATE_EPOCH", "ZERO_AR_DATE",
        "LD_CLASSIC", "LD_DYLIB_INSTALL_NAME", "LD_NO_ADHOC_CODESIGN", "LD_NO_UUID", "LD_DEDUPLICATE",
        "LD_WARN_DUPLICATE_LIBRARIES", "LIBRARY_SEARCH_PATHS", "FRAMEWORK_SEARCH_PATHS", "SWIFT_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_FALLBACK_FRAMEWORK_PATH", "XCODE_DEFAULT_TOOLCHAIN_OVERRIDE",
    ]) {
        if *name == "DEVELOPER_DIR" { continue; } // Keyed by developer_dir.
        h.field(name);
        let value = env::var_os(name);
        h.field([u8::from(value.is_some())]);
        h.field(value.unwrap_or_default().as_encoded_bytes());
    }
    Some(())
}

fn parse(said: &str, bin: &Path) -> Option<Vec<String>> {
    let mut lines = said.lines();
    lines.next()?.strip_prefix("Apple clang version ")?;
    lines.next()?.strip_prefix("Target: ")?;
    lines.next()?.strip_prefix("Thread model: ")?;
    if lines.next()?.strip_prefix("InstalledDir: ")? != bin.to_str()? { return None; }
    let argv = driver::quoted(lines.next()?)?;
    // Includes warnings, configuration files and extra jobs such as dsymutil.
    lines.next().is_none().then_some(argv)
}

// Empty entries are typed by position: only -o, -map and the ordered
// positional inputs can vary. In particular a library or an option value
// spelling the same path as an input is never subject to replacement.
fn slot(arg: &mut String, value: &str, capture: bool) -> Option<()> {
    if capture && arg == value {
        arg.clear();
    } else if !capture && arg.is_empty() {
        arg.push_str(value);
    } else {
        return None;
    }
    Some(())
}

fn bind(argv: &mut [String], shape: &Shape<'_>, bin: &Path, capture: bool) -> Option<String> {
    let mut dependencies = Hasher::derive_key("forge cc Darwin link dependencies v1");
    let mut inputs = shape.inputs.iter();
    let mut output = Some(shape.output);
    let mut map = shape.map;
    let (mut sdk, mut macos, mut runtime) = (false, false, false);
    let mut args = argv.get_mut(1..)?.iter_mut();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" => slot(args.next()?, output.take()?, capture)?,
            "-map" => slot(args.next()?, map.take()?, capture)?,
            "-platform_version" if !macos => {
                if args.next()? != "macos" { return None; }
                args.nth(1)?;
                macos = true;
            }
            "-syslibroot" if !sdk => {
                let root = Path::new(args.next()?);
                if !root.is_absolute() { return None; }
                native_cache::xcode_sdk_identity(root, &mut dependencies)?;
                for name in ["libSystem.tbd", "libc++.tbd", "libobjc.tbd"] {
                    stamp(&root.join("usr/lib").join(name), &mut dependencies)?;
                }
                sdk = true;
            }
            "-lto_library" => stamp(Path::new(args.next()?), &mut dependencies)?,
            _ if arg.starts_with("-L") || arg.starts_with("-F") => {
                // In particular, re-check libraries shadowing SDK runtimes.
                // Outputs may share this directory, so track the directory's
                // identity without its modification time.
                let dir = Path::new(&arg[2..]);
                match fs::metadata(dir) {
                    Ok(md) if md.is_dir() => {
                        use std::os::unix::fs::MetadataExt;
                        dependencies.field(md.dev().to_le_bytes());
                        dependencies.field(md.ino().to_le_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => dependencies.field("absent"),
                    _ => return None,
                }
                if arg.starts_with("-L") {
                    for name in ["System", "c++", "objc"] {
                        for suffix in ["tbd", "dylib", "a"] {
                            stamp(&dir.join(format!("lib{name}.{suffix}")), &mut dependencies)?;
                        }
                    }
                }
            }
            "-object_path_lto" | "-platform_version" | "-syslibroot" => return None,
            _ if arg.starts_with('-') => {
                let n = match darwin_option(arg)? {
                    Meaning::Nothing(n) | Meaning::Exports(n) => n,
                    Meaning::Symbol => 1,
                    _ => return None,
                };
                if n != 0 { args.nth(n - 1)?; }
            }
            _ if inputs.len() != 0 => slot(arg, inputs.next()?, capture)?,
            _ => {
                let path = Path::new(arg);
                if runtime || !path.starts_with(bin.parent()?.join("lib/clang")) || !path.ends_with("libclang_rt.osx.a") || !path.is_file() {
                    return None;
                }
                stamp(path, &mut dependencies)?;
                runtime = true;
            }
        }
    }
    (macos && sdk && runtime && output.is_none() && map.is_none() && inputs.len() == 0).then(|| dependencies.hex())
}

// A script can occupy the same sysroot path. Let Clang invoke it through
// the alias with its original arguments, without injecting -flavor darwin.
fn rust_lld(alias: &Path) -> Option<PathBuf> {
    use object::macho::{FAT_CIGAM, FAT_CIGAM_64, FAT_MAGIC, FAT_MAGIC_64, MH_CIGAM, MH_CIGAM_64, MH_MAGIC, MH_MAGIC_64};
    if !alias.is_absolute() || !alias.ends_with("ld64.lld") { return None; }
    let real = alias.canonicalize().ok()?;
    let suffix = format!("lib/rustlib/{}/bin/rust-lld", crate::wrapper::HOST_TARGET);
    if !real.ends_with(suffix) || !real.is_file() { return None; }
    let mut magic = [0; 4];
    fs::File::open(&real).ok()?.read_exact(&mut magic).ok()?;
    match u32::from_be_bytes(magic) {
        MH_MAGIC | MH_CIGAM | MH_MAGIC_64 | MH_CIGAM_64 | FAT_MAGIC | FAT_CIGAM | FAT_MAGIC_64 | FAT_CIGAM_64 => Some(real),
        _ => None,
    }
}

pub(super) fn prepare(launch: &Launch<'_>, args: &[String], phase: Phase) -> Option<Plan> {
    prepare_during(launch, args, phase, |_| {})
}

fn prepare_during(launch: &Launch<'_>, args: &[String], phase: Phase, during: impl FnOnce(&Path)) -> Option<Plan> {
    if !cfg!(target_os = "macos") || driver::ended() || env::var_os("FORGE_CC_LINK_PLAN").is_some_and(|s| s == "0")
        || args.iter().any(|a| a.is_empty() || a.contains(['\n', '\r', '\0']))
        || args.iter().map(|a| a.len() + 1).sum::<usize>() > 128 << 10 {
        return None;
    }
    let root = match phase {
        Phase::Plain => launch.batch?.1,
        _ => launch.lto.as_ref().ok()?.as_path(),
    };
    let mut h = Hasher::derive_key("forge cc Darwin link plan v2");
    h.field([phase as u8]);
    h.field(launch.lang.name());
    let shape = Shape::read(args, &mut h)?;
    environment(&mut h)?;
    let system = matches!(phase, Phase::Plain) && shape.lld.is_none();
    let bin = tools(launch.compiler, &mut h, system)?;
    let apple = bin.join("ld");
    let linker = shape.lld.map_or(apple.as_path(), Path::new);
    let real = if shape.lld.is_some() {
        rust_lld(linker)?
    } else {
        let real = linker.canonicalize().ok()?;
        if real != apple { return None; }
        real
    };
    tool_identity(&real, &mut h, system)?;
    let key = h.hex();
    let store = Store::new(root);
    let seal = |json: &str| {
        let mut h = Hasher::derive_key("forge cc Darwin link command v1");
        h.field(&key);
        h.field(json);
        h.hex()
    };
    let restore = || {
        let data = store.read_direct(&key, 512 << 10)?;
        let (expected, json) = data.split_once('\n')?;
        if seal(json) != expected { return None; }
        let (_, dependencies, mut argv): (String, String, Vec<String>) = serde_json::from_str(json).ok()?;
        if Path::new(argv.first()?) != linker || bind(&mut argv, &shape, &bin, false)? != dependencies {
            return None;
        }
        Some(Plan {
            argv,
            replay: Some(real.clone()),
            phase,
            cached: true,
        })
    };
    if let Some(plan) = restore() {
        during(&bin);
        return Some(plan);
    }
    let child = launch.compiler().args(args).arg("-###").env("LC_ALL", "C")
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().ok()?;
    during(&bin);
    let out = child.wait_with_output().ok()?;
    if !out.status.success() || !out.stdout.is_empty() { return None; }
    let said = std::str::from_utf8(&out.stderr).ok()?;
    let argv = parse(said, &bin)?;
    if Path::new(argv.first()?) != linker { return None; }
    let mut template = argv.clone();
    let dependencies = bind(&mut template, &shape, &bin, true)?;
    let json = serde_json::to_string(&(said.lines().next()?, dependencies, template)).ok()?;
    store.write_direct(&key, &format!("{}\n{json}", seal(&json))).ok()?;
    launch.say("resolved link plan with the compiler");
    // The dry run supplied these exact arguments. Only the later cache
    // hits need to rebind the input and output slots. Keep both LTO phases
    // on the compiler for their initial reference and final links.
    let replay = matches!(phase, Phase::Plain).then_some(real);
    Some(Plan {
        argv,
        replay,
        phase,
        cached: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn selection(env: Option<&str>, paths: &[PathBuf; 4]) -> (PathBuf, String) {
        let mut h = Hasher::derive_key("link test");
        let dir = developer_dir(env.map(PathBuf::from), paths.each_ref().map(PathBuf::as_path), &mut h).unwrap();
        (dir, h.hex())
    }

    #[test]
    fn developer_dir_follows_xcselect_precedence() {
        let dir = crate::private_tmp::PrivateDir::new("xcselect").unwrap();
        let local = |path: &str| dir.path().join(path.strip_prefix('/').unwrap());
        let paths = XCODE_SELECTORS.map(local);
        for path in &paths {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
        }
        fs::write(local("/usr/share/xcode-select/xcode_dir_path"), "/oldest\n").unwrap();
        assert_eq!(selection(None, &paths).0, Path::new("/oldest"));
        symlink("/legacy", local("/usr/share/xcode-select/xcode_dir_link")).unwrap();
        assert_eq!(selection(None, &paths).0, Path::new("/legacy"));
        symlink("/db", local("/var/db/xcode_select_link")).unwrap();
        assert_eq!(selection(None, &paths).0, Path::new("/db"));
        fs::write(local("/var/select/developer_dir"), "/selected\n").unwrap();
        assert_eq!(selection(None, &paths).0, Path::new("/selected"));
        assert_eq!(selection(Some("/env"), &paths).0, Path::new("/env"));
    }

    #[test]
    fn every_selector_changes_the_key_even_when_shadowed() {
        let dir = crate::private_tmp::PrivateDir::new("selectors").unwrap();
        let paths = ["first", "second", "third", "fourth"].map(|name| dir.path().join(name));
        let key = || selection(Some("/env"), &paths).1;
        let absent = key();
        assert_ne!(absent, selection(None, &paths).1);
        assert_ne!(absent, selection(Some("/other"), &paths).1);
        for path in &paths {
            symlink("/one", path).unwrap();
            let first = key();
            assert_ne!(first, absent);
            fs::remove_file(path).unwrap();
            symlink("/two", path).unwrap();
            let second = key();
            assert_ne!(second, first);
            fs::remove_file(path).unwrap();
            fs::write(path, "/two").unwrap();
            let file = key();
            assert_ne!(file, second);
            fs::write(path, "/two\n").unwrap();
            assert_ne!(key(), file);
            fs::remove_file(path).unwrap();
            assert_eq!(key(), absent);
        }
    }

    #[test]
    fn scripts_and_incomplete_universal_binaries_keep_the_full_identity() {
        let dir = crate::private_tmp::PrivateDir::new("local-compiler").unwrap();
        let path = dir.path().join("clang");
        let key = |system| {
            let mut h = Hasher::derive_key("tool test");
            tool_identity(&path, &mut h, system).unwrap();
            h.hex()
        };
        let mut keys = std::collections::BTreeSet::new();
        for bytes in [
            &b"#!/bin/sh\nexit 0\n"[..],
            b"#!/bin/sh\nexit 1\n",
            b"\xca\xfe\xba\xbe\xff\xff\xff\xff\0\0\0\0\0\0\0\0",
            b"\xfe\xed\xfa\xcf",
        ] {
            fs::write(&path, bytes).unwrap();
            assert!(installed_tool(&path).is_none());
            assert_eq!(key(true), key(false));
            assert!(keys.insert(key(true)));
        }
    }

    #[test]
    fn rust_lld_alias_requires_a_mach_o_binary() {
        let dir = crate::private_tmp::PrivateDir::new("linker").unwrap();
        let lld = dir.path().join(format!("lib/rustlib/{}/bin/rust-lld", crate::wrapper::HOST_TARGET));
        fs::create_dir_all(lld.parent().unwrap()).unwrap();
        fs::write(&lld, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&lld, fs::Permissions::from_mode(0o755)).unwrap();
        let alias = dir.path().join("ld64.lld");
        symlink(&lld, &alias).unwrap();
        assert_eq!(rust_lld(&alias), None);
        for magic in [0xfeed_face_u32, 0xfeed_facf, 0xcafe_babe, 0xcafe_babf] {
            for bytes in [magic.to_le_bytes(), magic.to_be_bytes()] {
                fs::write(&lld, bytes).unwrap();
                assert_eq!(rust_lld(&alias).unwrap(), lld.canonicalize().unwrap());
            }
        }
    }

    #[test]
    fn only_a_single_silent_link_job_is_eligible() {
        let header = "Apple clang version 21\nTarget: arm64-apple-darwin\nThread model: posix\nInstalledDir: /bin\n";
        let line = r#" "/bin/ld" "-o" "my app" "a.o""#;
        let bin = Path::new("/bin");
        assert_eq!(parse(&format!("{header}{line}\n"), bin).unwrap(), ["/bin/ld", "-o", "my app", "a.o"]);
        for extra in [r#" "/bin/dsymutil" "my app""#, "clang: warning: ignored flag", "Configuration file: foo", " (in-process)"] {
            assert!(parse(&format!("{header}{line}\n{extra}\n"), bin).is_none());
        }
        assert!(parse(&format!("{header}{line}"), Path::new("/other")).is_none());
    }

    #[test]
    fn only_typed_path_slots_can_change() {
        let dir = crate::private_tmp::PrivateDir::new("link-shape").unwrap();
        let file = |name| dir.path().join(name).to_str().unwrap().to_string();
        for path in ["a.o", "b.o"] {
            fs::write(file(path), b"\xcf\xfa\xed\xfe1234").unwrap();
        }
        fs::write(file("lib.a"), b"!<arch>\n").unwrap();
        let key = |args: &[&str]| {
            let args = args.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let mut h = Hasher::derive_key("link test");
            Shape::read(&args, &mut h)?;
            Some(h.hex())
        };
        let a = file("a.o");
        let b = file("b.o");
        let lib = file("lib.a");
        let base = key(&[&a, "-lm", &lib, "-o", "out", "-Wl,-map,first.map"]).unwrap();
        assert_eq!(key(&[&b, "-lm", &lib, "-o", "other", "-Wl,-map,next.map"]), Some(base.clone()));
        assert_ne!(key(&[&lib, "-lm", &a, "-o", "out", "-Wl,-map,first.map"]), Some(base));
        assert_ne!(key(&[&a, "-L", &a]), key(&[&a, "-L", &b]));
        for opt in ["-g", "-gline-tables-only", "-fsanitize=address", "--coverage", "-fprofile-arcs", "-fobjc-link-runtime",
            "-Wl,-adhoc_codesign", "-Wl,-unknown", "-Wl,-map,m,-unknown", "-unknown", "-Wl,@file", "@file"] {
            assert_eq!(key(&[&a, opt]), None, "{opt}");
        }
        assert_eq!(key(&[&a, "-o", "one", "-o", "two"]), None);
        assert_eq!(key(&[&a, "-Wl,-map,one", "-Xlinker", "-map", "-Xlinker", "two"]), None);
    }
}
