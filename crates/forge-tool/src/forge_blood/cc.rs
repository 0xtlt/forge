//! The short-lived BLOOD_CC driver. One process per job, including the
//! native link. The shared directory and its receipts live for one build,
//! what `reuse.rs` keeps for the next ones.
use super::reuse::{self, Members, State};
use super::{Job, Pgo, checks, space};
use crate::file_lock::LockedFile;
use crate::hash::{self, Hasher};
use crate::ir_front_end::{
    Failure, Mode, Objects, compile_profiled, env_var, exit_code, gnu_words, guarded, output,
    program, program_digest, run, salt, spawn_and_wait, timeout, write_object,
};
use crate::native_objects::OPAQUE_ENV;
use crate::private_tmp::PrivateDir;
use crate::store::Store;
use forge::ir::{OptSize, c_payload::SourceLang};
use object::{Object, ObjectSymbol};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Write as _};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::process::Command;

// Keep the Clang driver name for Blood's choice of LLD and --icf=safe.
pub(super) const DRIVER: &str = "forge-blood-clang";
pub(super) const HELPER: &str = "forge-blood-cc";
mod direct;
mod lto;
pub(super) use direct::{HELPER as LINKER, confirm_program, program_key};
pub(super) const RUNNER: &str = "forge-blood-run";
const OBJECTS: Objects = Objects {
    crate_name: "blood",
    output: "blood-object",
    made_by: "BLOOD_OBJECT_BY",
    compiler: "unknown",
    bad: "forge-blood-bad",
};

#[derive(Serialize, Deserialize)]
struct Config {
    clang: PathBuf,
    direct: Option<direct::Direct>,
    forge: bool,
    automatic: bool,
    support: bool,
    imports: bool,
    embed: bool,
    pic_tls: bool,
    store: PathBuf,
    identity: Option<String>,
    runner: Option<Runner>,
    /// The directory of a [`State`], if the build has one.
    state: Option<PathBuf>,
    /// The descriptor of its lock, which Blood and these jobs inherit.
    lock: Option<RawFd>,
    pgo: Pgo,
}

/// A diagnostic or compiler override outside both the database and object keys.
pub(super) fn opaque_env() -> bool {
    OPAQUE_ENV
        .iter()
        .any(|name| std::env::var_os(name).is_some())
}

/// The IR includes the effects of Blood's source, dependencies, std and
/// compile-time evaluation. Key compiler settings and the two executables
/// as well. A Clang launcher can inject arbitrary inputs on each invocation.
fn identity(blood: &Path, clang: &Path, mode: Mode, state: Option<&State>) -> Option<String> {
    // Even a build without a private database can hit the object store.
    // An opaque driver must see each invocation, including diagnostic jobs.
    if mode == Mode::Cache && (env_var("BLOOD_CC").is_some() || opaque_env()) {
        return None;
    }
    let mut h = Hasher::derive_key("forge store v2 blood compilers");
    h.field(salt("forge store v2 blood salt")?);
    h.field(mode.name());
    h.field(blood.as_os_str().as_encoded_bytes());
    h.field(program_digest(blood)?);
    if mode == Mode::Cache {
        h.field(clang.as_os_str().as_encoded_bytes());
        if let Some(state) = state {
            h.field(state.compiler());
        } else if cfg!(target_os = "macos") {
            // Even with --sysroot, the driver can read the default SDK's
            // settings when compiling IR without a private database.
            h.field(crate::native_cache::compiler_identity(clang)?);
        } else {
            let version = output(Command::new(clang).arg("--version")).ok()?;
            if !version.status.success() {
                return None;
            }
            h.field(program_digest(clang)?);
            h.field(version.stdout);
        }
        h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
        for name in [
            "SDKROOT",
            "DEVELOPER_DIR",
            "TOOLCHAINS",
            "MACOSX_DEPLOYMENT_TARGET",
            "COMPILER_PATH",
        ] {
            h.field(
                std::env::var_os(name)
                    .unwrap_or_default()
                    .as_encoded_bytes(),
            );
        }
    }
    Some(h.hex())
}

/// Mirror Blood's host cc_program selection before replacing BLOOD_CC.
/// Linux distributions can install only a versioned Clang driver.
pub(super) fn native_clang() -> io::Result<PathBuf> {
    let clang = find_clang();
    if clang.is_file() {
        std::path::absolute(clang)
    } else {
        Ok(clang)
    }
}

fn find_clang() -> PathBuf {
    if let Some(cc) = env_var("BLOOD_CC") {
        return program("clang", Some(&cc));
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    if path.is_empty() {
        return "/usr/bin/clang".into();
    }
    // Resolving the basename again could select a non-executable shadow.
    if cfg!(target_os = "linux")
        && let Some(file) = newest_clang(&path)
    {
        return match file.to_str() {
            Some(name) => program("clang", Some(name)),
            None => file,
        };
    }
    program("clang", None)
}

/// The first executable of the highest major version on `path`.
fn newest_clang(path: &OsStr) -> Option<PathBuf> {
    let begun = std::time::Instant::now();
    let mut dirs: Vec<_> = std::env::split_paths(path).collect();
    // On merged systems /bin and /usr/bin name the same directory. Scan it
    // once. To resolve a slow directory can cost more than to read one
    // twice, and its second name never has a newer driver.
    let mut seen = std::collections::HashSet::new();
    let mut near = 0..super::NEAR;
    dirs.retain(|dir| {
        let real = near.next().and_then(|_| dir.canonicalize().ok());
        seen.insert(real.unwrap_or_else(|| dir.clone()))
    });
    select_clang(begun, &dirs, |dir| fs::read_dir(dir))
}

fn select_clang(
    begun: std::time::Instant,
    dirs: &[PathBuf],
    read_dir: impl Fn(&Path) -> io::Result<fs::ReadDir> + Sync,
) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let drivers = checks::look_up(begun, dirs, |dir| clang_drivers(read_dir(dir)?));
    // A directory still unreadable after the serial retry could win by version or PATH order.
    if drivers
        .iter()
        .any(|result| result.as_ref().is_err_and(checks::resource_exhausted))
    {
        return None;
    }
    let mut newest = None;
    for (major, file) in drivers.into_iter().flatten().flatten() {
        if newest.as_ref().is_some_and(|(best, _)| major <= *best) {
            continue;
        }
        if fs::metadata(&file).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0) {
            newest = Some((major, file));
        }
    }
    newest.map(|(_, file)| file)
}

/// Entries named `clang-<major>`, executable or not.
fn clang_drivers(entries: fs::ReadDir) -> io::Result<Vec<(u32, PathBuf)>> {
    let mut drivers = Vec::new();
    for entry in entries {
        let file = match entry {
            Ok(file) => file,
            Err(e) if checks::resource_exhausted(&e) => return Err(e),
            Err(_) => continue,
        };
        let name = file.file_name();
        if let Some(major) = name
            .to_str()
            .and_then(|s| s.strip_prefix("clang-"))
            .filter(|s| !s.starts_with(['0', '+']))
            .and_then(|s| s.parse().ok())
        {
            drivers.push((major, file.path()));
        }
    }
    Ok(drivers)
}

/// A lock that this process alone has: the kernel releases it even when
/// Forge is killed.
pub(super) fn alive(dir: &Path) -> Option<LockedFile> {
    fs::File::create(dir.join("alive"))
        .and_then(LockedFile::exclusive)
        .ok()
}

/// Is the Forge of this build gone? Blood goes on, and could put its product
/// in the place of a newer build's.
fn abandoned(dir: &Path) -> bool {
    fs::File::open(dir.join("alive")).is_ok_and(|file| file.try_lock_shared().is_ok())
}

/// Blood probes Clang config files through the resolved driver. A Clang
/// symlink to a differently named executable cannot carry that proof in
/// 0.0.25. Expose a regular driver, with Forge as its kernel interpreter,
/// so that every probe and compiler job reaches the same implementation.
/// Where the kernel cannot start one, the ordinary symlink builds as well,
/// and Blood decides whether its results can be kept.
fn driver(helper: &Path) -> io::Result<PathBuf> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let path = helper.with_file_name(DRIVER);
    // Long paths and whitespace cannot be represented in a shebang.
    if reuse::shebang_safe(helper.parent().unwrap()) {
        let text = format!("#!{} --forge-blood-cc\n", helper.display());
        if !fs::symlink_metadata(&path).is_ok_and(|m| {
            m.is_file()
                && m.mode() & 0o7777 == 0o700
                && m.len() == text.len() as u64
                && fs::read(&path).is_ok_and(|bytes| bytes == text.as_bytes())
        }) {
            write_object(&path, text.as_bytes())?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        }
        if may_execute(&path) {
            return Ok(path);
        }
    }
    if fs::read_link(&path).ok().as_deref() != Some(helper) {
        let _ = fs::remove_file(&path);
        std::os::unix::fs::symlink(helper, &path)?;
    }
    Ok(path)
}

/// Whether the kernel would start this file. On Linux the answer is no for
/// any regular file of a file system mounted with `noexec`.
fn may_execute(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a string that ends with a zero byte.
    unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 }
}

/// Blood can retain a complete executable. Only an explicit link override
/// needs another database. Development builds and launchers can still
/// share the ordinary database with release builds.
pub(super) fn link_override(job: &Job<'_>) -> bool {
    cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && !job.run
        && job.mode == Mode::Forge
        && !job.opts.no_embed_ir
        && (job
            .opts
            .rest
            .iter()
            .take_while(|a| *a != "--")
            .any(|a| a == "--lto" || a.starts_with("--lto="))
            || ["BLOOD_LTO", "BLOOD_NO_LTO", "BLOOD_LD"]
                .iter()
                .any(|name| std::env::var_os(name).is_some()))
}

pub(super) fn install(
    job: &Job,
    dir: &Path,
    state: Option<&State>,
    command: &mut Command,
    pgo: Pgo,
    linker: Option<PathBuf>,
) -> io::Result<Option<PrivateDir>> {
    // Blood keys its objects by the path of the compiler too.
    let helper = state.map_or(dir, State::dir).join(HELPER);
    command.env("BLOOD_CC", driver(&helper)?);
    // A kernel interpreter path must be short and contain no whitespace,
    // even if TMPDIR or the Forge installation path contains spaces.
    let alias = (job.run && state.is_none())
        .then(|| PrivateDir::new_in(Path::new("/tmp"), "blood-run"))
        .transpose()?;
    let runner = if let Some(alias) = &alias {
        let path = alias.path().join(RUNNER);
        std::os::unix::fs::symlink(&helper, &path)?;
        Some(Runner::new(path, command))
    } else {
        job.run
            .then(|| Runner::new(helper.with_file_name(RUNNER), command))
    };
    let staticlib = job.emit == super::EmitKind::StaticLib;
    let support = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && job.mode == Mode::Forge
        && env_var("BLOOD_CC").is_none()
        && !opaque_env();
    let direct = if !staticlib
        && support
        && let (Some(state), Some(linker)) = (state, linker)
    {
        direct::Direct::prepare(&job.clang, linker, state.dir())
    } else {
        None
    };
    if direct.is_some() {
        command.env("BLOOD_DIRECT_LD", "1");
    }
    let config = Config {
        identity: identity(job.blood, &job.clang, job.mode, state),
        runner,
        pgo,
        state: state.map(|state| state.dir().to_owned()),
        lock: state.map(State::share_lock),
        clang: job.clang.clone(),
        forge: job.mode == Mode::Forge,
        automatic: job.automatic,
        support,
        imports: !staticlib
            && support
            && !job.run
            && !job.opts.no_embed_ir
            && job.pgo == Pgo::Off
            && !job.opts.rest.iter().any(|a| a == "--dev")
            && !link_override(job),
        direct,
        embed: !job.opts.no_embed_ir && !staticlib,
        pic_tls: staticlib,
        store: std::path::absolute(Store::default_root())?,
    };
    fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
    if state.is_none() {
        std::os::unix::fs::symlink(std::env::current_exe()?, &helper)?;
    }
    Ok(alias)
}

pub(crate) fn stand_in(name: &OsStr) -> Option<i32> {
    // The stand-in can outlive the build. Its directory is in the
    // environment, as Blood only knows the one path.
    let dir = PathBuf::from(std::env::var_os(super::UNDER)?);
    let name = Path::new(name).file_name()?;
    if name != HELPER && name != DRIVER && name != RUNNER && name != LINKER {
        return None;
    }
    let args: Result<Vec<_>, _> = std::env::args_os()
        .skip(1)
        .map(|a| a.into_string())
        .collect();
    let code = args
        .map_err(|_| io::Error::other("non-UTF-8 Blood compiler job"))
        .and_then(|args| job(&dir, &args, name == LINKER));
    Some(code.unwrap_or_else(|e| {
        // Blood may capture or abbreviate a failed compiler job's stderr.
        let _ = fs::write(dir.join("failure"), e.to_string());
        eprintln!("forge blood: {e}");
        1
    }))
}

// The native interpreter inherits Blood's environment, including its
// profile filtering. Keep overridden values in that environment under
// per-invocation names. Only names go into the on-disk configuration.
#[derive(Serialize, Deserialize)]
struct Runner {
    path: PathBuf,
    names: Vec<(String, String)>,
}

impl Runner {
    fn new(path: PathBuf, command: &mut Command) -> Self {
        let nonce = crate::private_tmp::random_u128();
        let names: Vec<_> = command
            .get_envs()
            .map(|(key, _)| {
                let key = key.to_string_lossy().into_owned();
                let saved = format!("__FORGE_BLOOD_{nonce:032x}_{key}");
                (key, saved)
            })
            .collect();
        for (key, saved) in &names {
            if let Some(value) = std::env::var_os(key) {
                command.env(saved, value);
            }
        }
        Self { path, names }
    }

    fn restore(self, app: &mut Command) {
        let mut env: BTreeMap<_, _> = std::env::vars_os().collect();
        for (key, saved) in self.names {
            env.remove(OsStr::new(&key));
            if let Some(value) = env.remove(OsStr::new(&saved)) {
                env.insert(key.into(), value);
            }
        }
        app.env_clear().envs(env);
    }
}

fn run_image(dirs: [&Path; 2], path: &str) -> io::Result<PathBuf> {
    let image = Path::new(path).canonicalize()?;
    if !dirs.iter().any(|dir| image.starts_with(dir)) {
        return Err(io::Error::other("Blood run image outside private staging"));
    }
    Ok(image)
}

fn run_application(
    dir: &Path,
    config: &Config,
    path: &str,
    args: &[String],
    runner: Runner,
) -> io::Result<i32> {
    let state = config.state(dir);
    let launcher = run_image([dir, state], path)?;
    let Some((image, _file, objects)) = reuse::program(state, &launcher) else {
        let why = "Blood's run image has no verified program";
        reuse::reject(dir, state, &launcher, why)?;
        return Err(io::Error::other(why));
    };
    let receipt = dir.join("linked");
    if !receipt.exists() {
        fs::write(receipt, retained(&objects, Link::Native))?;
    }
    fs::write(dir.join("started"), "")?;
    // Workspace runs in 0.0.25 stage a private, per-process copy in
    // <db>/run with a dotted suffix. On Linux the frontend executes
    // native images through the descriptor and scripts by path. We
    // replaced the image with a script, so pin the verified image here.
    #[cfg(target_os = "linux")]
    let image = if launcher.parent().is_some_and(|p| p.ends_with("run"))
        && launcher.extension().is_some()
    {
        use std::os::fd::AsRawFd;
        PathBuf::from(format!("/proc/self/fd/{}", _file.as_raw_fd()))
    } else {
        image
    };
    let mut app = Command::new(image);
    app.args(args);
    runner.restore(&mut app);
    if let Some(lock) = config.lock {
        reuse::withhold(lock);
    }
    Ok(run(app))
}

#[derive(Clone, Copy)]
pub(super) enum Link {
    Native,
    Restored,
    StaticLib,
}

/// The receipt of a product whose link was verified in an earlier build.
pub(super) fn retained(objects: &Members, link: Link) -> String {
    let mut lines: Vec<_> = objects
        .iter()
        .map(|(name, digest, by)| retained_object(by, name, digest))
        .collect();
    let source = match link {
        Link::Native => "Blood's native link",
        Link::Restored => "the relink",
        Link::StaticLib => "Blood's staticlib archive",
    };
    lines.push(format!(
        "verified {} application object(s) at {source} of the retained product",
        objects.len()
    ));
    lines.join("\n")
}

fn retained_object(by: &str, name: &str, digest: &str) -> String {
    format!("{by} retained {name} object={digest}")
}

/// Who compiles the application objects.
pub(super) fn producer(forge: bool) -> &'static str {
    if forge { "Forge" } else { "Clang" }
}

/// Blood 0.0.25 passes an absolute SDK path to both IR jobs and the link.
/// A missing operand must never swallow another option or a response file.
fn sysroot<'a>(
    flag: &'a str,
    rest: &mut impl Iterator<Item = &'a str>,
) -> io::Result<Option<&'a Path>> {
    let path = if matches!(flag, "-isysroot" | "--sysroot") {
        rest.next().unwrap_or_default()
    } else if let Some(path) = flag
        .strip_prefix("-isysroot")
        .or_else(|| flag.strip_prefix("--sysroot="))
    {
        path
    } else {
        return Ok(None);
    };
    if !Path::new(path).is_absolute() || path.contains(['\0', '\r', '\n']) {
        return Err(io::Error::other("invalid Blood sysroot"));
    }
    Ok(Some(Path::new(path)))
}

/// Blood puts files in the response and driver options after the output.
/// A direct LLD invocation has no driver response.
struct Response<'a> {
    inputs: &'a [String],
    sdk: bool,
}

fn unsupported_input(input: &str) -> io::Error {
    io::Error::other(format!("unsupported Blood link input {input}"))
}

// The ELF driver uses these in addition to the SDK form's options.
// An arbitrary -Wl list could pass a file or consume the next object.
fn elf_link_option(arg: &str) -> bool {
    arg.starts_with("-fuse-ld=")
        || arg.starts_with("--ld-path=")
        || matches!(
            arg,
            "-pthread" | "-static" | "-shared" | "-pie" | "-no-pie" | "-rdynamic" | "-s"
                | "-Wl,--no-dependent-libraries" | "-Wl,--gc-sections"
                | "-Wl,--build-id=none" | "-Wl,--build-id=sha1" | "-Wl,-z,relro,-z,now"
                | "-Wl,--push-state" | "-Wl,--as-needed" | "-Wl,--pop-state"
                | "-Wl,--icf=safe" | "-Wl,-z,pack-relative-relocs"
                | "-Wl,-z,nopack-relative-relocs" | "-Wl,--emit-relocs" | "-Wl,-s"
        )
}

// Direct jobs use Clang's x86-64 ELF plan with Blood's link options.
// An unknown switch could take the next path as its operand.
fn direct_link_option(arg: &str) -> bool {
    arg.starts_with("-L")
        || arg.starts_with("--sysroot=")
        || arg.starts_with("--build-id=")
        || matches!(
            arg,
            "--threads=1" | "--rsp-quoting=posix" | "--hash-style=gnu" | "--hash-style=both" | "--hash-style=sysv"
                | "--build-id" | "--eh-frame-hdr" | "--enable-new-dtags" | "--no-add-needed"
                | "-pie" | "--pie" | "-static" | "-Bstatic" | "-Bdynamic" | "-s"
                | "--no-dependent-libraries" | "--gc-sections" | "--icf=safe"
                | "--push-state" | "--pop-state" | "--as-needed" | "--no-as-needed"
                | "--start-group" | "--end-group" | "-lm" | "-ldl" | "-lpthread" | "-lc"
                | "-lgcc" | "-lgcc_s" | "-lunwind" | "-latomic" | "-lrt"
        )
}

// These switches take a separate operand. Clang also joins "-l name"
// before invoking the linker, so check both spellings.
fn reserved_library_option(arg: &str) -> bool {
    matches!(
        arg,
        "-lazy_framework" | "-lazy_library" | "-load" | "-load_hidden" | "-lto_library"
    )
}

/// Classify the original arguments once. Only positional objects can
/// satisfy the build's receipts, even if a search path or library ends in .o.
fn link_objects<'a>(
    response: Option<&Response<'a>>,
    flags: &'a [String],
) -> io::Result<Vec<&'a str>> {
    let invalid = || io::Error::other("unrecognized Blood link command");
    let mut objects = Vec::new();
    let mut file = |arg: &'a str| {
        if arg.starts_with('-') {
            return Err(invalid());
        }
        if arg.starts_with('@') {
            return Err(unsupported_input(arg));
        }
        if arg.ends_with(".o") {
            objects.push(arg);
        } else if arg.ends_with(".a") {
            check_standard_archive(arg)?;
        } else {
            return Err(unsupported_input(arg));
        }
        Ok(())
    };
    if let Some(response) = response {
        for input in response.inputs {
            file(input)?;
        }
    }
    let sdk = response.is_some_and(|r| r.sdk);
    let direct = response.is_none();
    let mut flags = flags.iter().map(String::as_str);
    while let Some(arg) = flags.next() {
        let separate = matches!(arg, "-L" | "-l")
            || !direct && matches!(arg, "-framework" | "-F")
            || !sdk && matches!(arg, "-u" | "-rpath")
            || direct && matches!(arg, "-m" | "-z" | "-dynamic-linker" | "--dynamic-linker");
        match arg {
            _ if reserved_library_option(arg) => return Err(invalid()),
            _ if separate => {
                let value = flags.next().ok_or_else(invalid)?;
                if value.is_empty()
                    || value.starts_with(['-', '@'])
                    || arg == "-l" && reserved_library_option(&format!("-l{value}"))
                {
                    return Err(invalid());
                }
            }
            _ if direct && direct_link_option(arg) => {}
            _ if direct => file(arg)?,
            "-target" => {
                let value = flags.next().ok_or_else(invalid)?;
                let triple = forge::Triple::parse(value).map_err(|_| invalid())?;
                if triple.os == forge::codegen::OperatingSystem::Unknown {
                    return Err(invalid());
                }
            }
            "-Wl,-dead_strip" | "-Wl,-no_deduplicate" | "-Wl,-x" => {}
            _ if ["--target=", "-F", "-L", "-l"]
                .iter()
                .any(|p| arg.strip_prefix(p).is_some_and(|s| !s.is_empty())) => {}
            _ if !sdk && elf_link_option(arg) => {}
            _ => file(arg)?,
        }
    }
    Ok(objects)
}

fn job(dir: &Path, args: &[String], linker: bool) -> io::Result<i32> {
    let args = match args {
        [verb, _, argv @ ..] if !linker && verb == "--forge-blood-cc" => argv,
        _ => args,
    };
    let mut config: Config = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    if let [verb, path, argv @ ..] = args
        && verb == "--forge-blood-run"
        && let Some(runner) = config.runner.take()
    {
        return run_application(dir, &config, path, argv, runner);
    }
    if let Some(state) = &config.state
        && args.iter().any(|arg| arg == "-o")
    {
        // Without it, the limit is less exact. That is no reason to fail.
        let _ = space::grows(state);
    }
    if linker {
        return config
            .direct
            .as_ref()
            .ok_or_else(|| io::Error::other("unexpected direct linker job"))?
            .invoke(&config, dir, args);
    }
    if let Some(direct) = &config.direct
        && let Some(code) = direct.probe(dir, &config.clang, args)
    {
        return code;
    }
    let mut clang = Command::new(&config.clang);
    clang.args(args);
    // Blood renames the compiler output before linking. Verify the bytes
    // named in its response file, not just that a helper ran somewhere.
    if let Some(at) = args.iter().position(|arg| arg.starts_with('@')) {
        let (prefix, rest) = args.split_at(at);
        let invalid = || io::Error::other("unrecognized Blood link command");
        let mut options = prefix.iter().map(String::as_str);
        if let Some(flag) = options.next()
            && (!matches!(sysroot(flag, &mut options), Ok(Some(_))) || options.next().is_some())
        {
            return Err(invalid());
        }
        let [rsp, out, dest, flags @ ..] = rest else {
            return Err(invalid());
        };
        if out != "-o" || dest.starts_with('@') {
            return Err(invalid());
        }
        let inputs = gnu_words(&fs::read_to_string(&rsp[1..])?)
            .ok_or_else(|| io::Error::other("invalid Blood link response file"))?;
        let response = Response {
            inputs: &inputs,
            sdk: !prefix.is_empty(),
        };
        if response.sdk {
            // Never replay the default ELF link recipe with a custom SDK.
            config.support = false;
        }
        return link(&config, dir, clang, dest, Some(response), flags);
    }
    if let [compile_flag, flags @ .., out, dest, sep, input] = args
        && compile_flag == "-c"
        && out == "-o"
        && sep == "--"
        && input.ends_with(".ll")
    {
        let ir = fs::read_to_string(input)?;
        if let Some(name) = application(&ir) {
            let name = name.to_owned();
            let level = match level(flags, &ir) {
                Ok(level) => level,
                Err(reason) if config.automatic => {
                    return config.native(dir, clang, Path::new(dest), &name, &reason.to_string());
                }
                Err(e) => return Err(e),
            };
            return config.object(dir, clang, Path::new(dest), &name, ir, flags, level);
        }
        if config.support
            && let Some(code) = config.support_object(Path::new(dest), ir, flags)?
        {
            return Ok(code);
        }
    } else if args
        .iter()
        .any(|a| a.ends_with(".ll") || a.ends_with(".bc"))
    {
        return Err(io::Error::other("unrecognized Blood IR job"));
    }
    if config.support
        && let Some(key) = native_probe(dir, &config.clang, args)
    {
        if let Ok(bytes) = fs::read(&key) {
            io::stderr().write_all(&bytes)?;
            return Ok(0);
        }
        let result = output(&mut clang)?;
        if result.status.success()
            && result.stdout.is_empty()
            && !result.stderr.is_empty()
            && result.stderr.len() <= 65536
            && native_probe(dir, &config.clang, args).as_ref() == Some(&key)
        {
            let _ = write_object(&key, &result.stderr);
        }
        io::stdout().write_all(&result.stdout)?;
        io::stderr().write_all(&result.stderr)?;
        return Ok(exit_code(result.status));
    }
    // A native compile could read a header outside the workspace. Its
    // inputs cannot be certified by the local source inventory.
    if args != ["--version"]
        && args != ["-v", "--target=x86_64-unknown-linux-gnu"]
        && args != ["-v", "--target=x86_64-unknown-linux-gnu", "-###"]
        && args != ["-v", "-###"]
        && dir.join(reuse::unchanged::system::ENABLED).is_file()
    {
        fs::write(dir.join("foreign-job"), [])?;
    }
    // Clang still handles other probes, native sources and support
    // units that cannot be represented in Forge IR.
    Ok(run(clang))
}

/// The driver can ask twice for the same host features. This dry run
/// consumes no input and produces only Clang's command on stderr. Keep
/// it in this attempt's private directory, never in the object store.
/// A compiler override, script, extra option or different working
/// directory must reach the requested driver.
fn native_probe(dir: &Path, clang: &Path, args: &[String]) -> Option<PathBuf> {
    use crate::store::FileIdentity;
    use std::io::Read;

    if args != [
        "-march=native",
        "--target=x86_64-unknown-linux-gnu",
        "-E",
        "-x",
        "c",
        "-",
        "-###",
    ] || !dir.join("diagnostics").is_file()
    {
        return None;
    }
    let exe = clang.canonicalize().ok()?;
    let stamp = FileIdentity::from_path(&exe)?;
    let mut magic = [0; 4];
    fs::File::open(&exe).ok()?.read_exact(&mut magic).ok()?;
    if magic != *b"\x7fELF" {
        return None;
    }
    let mut h = Hasher::derive_key("forge blood native probe");
    h.field(exe.as_os_str().as_encoded_bytes());
    h.field(stamp.stamp_string());
    h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    Some(dir.join(format!("cpu-{}", h.hex())))
}

/// The frontend emitter owns @blood$<package>_<name>$<id>. An entry shard
/// only *declares* it. Standard library bodies and inline copies alone never
/// count. Compile the entire module, including its private helpers.
fn application(ir: &str) -> Option<&str> {
    ir.lines()
        .filter_map(|line| line.strip_prefix("define "))
        .find_map(|line| {
            if line.starts_with("available_externally ")
                || line.starts_with("linkonce_odr ")
                || line.starts_with("weak_odr ")
            {
                return None;
            }
            let (_, definition) = line.split_once('@')?;
            let (name, _) = definition.split_once('(')?;
            let name = name.trim_matches('"');
            application_symbol(name).then_some(name)
        })
}

fn application_symbol(name: &str) -> bool {
    // Blood's shard planner classifies private labels after stripping
    // "priv.<file>.". The synthetic ownership sinks have no source owner.
    let Some(mut label) = name.strip_prefix("blood$") else {
        return false;
    };
    if let Some(private) = label.strip_prefix("priv.") {
        let Some((file, tail)) = private.split_once('.') else {
            return false;
        };
        if file == "_own" {
            return false;
        }
        label = tail;
    }
    !label.starts_with("std.") && label.contains('$')
}

/// The actual cc flags, including Blood's effective optimization level.
/// Never silently lose instrumentation or accept bitcode in place of code.
fn level(flags: &[String], ir: &str) -> io::Result<(u8, OptSize)> {
    // A native CPU can pass over a hundred features for one module.
    // Read its attribute groups once, and only for jobs that need them.
    let lists = std::cell::OnceCell::new();
    let data_only = std::cell::OnceCell::new();
    let lists_feature = |feature: &str| {
        let lists = lists.get_or_init(|| {
            ir.lines()
                .filter(|l| l.starts_with("attributes #"))
                .filter_map(|l| l.split_once("\"target-features\"=\"")?.1.split('"').next())
                .map(|list| list.split(',').collect::<std::collections::HashSet<_>>())
                .collect::<Vec<_>>()
        });
        !lists.is_empty() && lists.iter().all(|list| list.contains(feature))
    };
    let mut level = None;
    let mut has_sdk = false;
    let mut flags = flags.iter().map(String::as_str);
    while let Some(flag) = flags.next() {
        let opt = match flag {
            "-O0" => (0, OptSize::None),
            "-O1" => (1, OptSize::None),
            "-O2" => (2, OptSize::None),
            "-O3" => (3, OptSize::None),
            "-Os" => (2, OptSize::Size),
            "-Oz" => (2, OptSize::MinSize),
            // Blood 0.0.26 fixes the directory in debug and coverage metadata.
            // These exact flags stay in the object key and do not change the IR.
            "-ffile-compilation-dir=."
            | "-fdebug-compilation-dir=."
            | "-ffp-contract=off"
            | "-Wno-override-module"
            | "-ffunction-sections"
            | "-fdata-sections"
            | "-faddrsig"
            | "-Werror=frame-larger-than"
            | "-fPIC"
            | "-gline-tables-only" => continue,
            s if s.starts_with("-mcpu=")
                || s.starts_with("-march=")
                || s.starts_with("--target=") =>
            {
                continue;
            }
            _ if !has_sdk && sysroot(flag, &mut flags)?.is_some() => {
                has_sdk = true;
                continue;
            }
            // `BLOOD_CPU=native` names each feature of the host this way.
            "-Xclang"
                if flags.next() == Some("-target-feature")
                    && flags.next() == Some("-Xclang")
                    && flags.next().is_some_and(|feature| {
                        lists_feature(feature)
                            || (feature.starts_with(['+', '-'])
                                && *data_only.get_or_init(|| {
                                    // No functions to annotate in a constant pool.
                                    ir.starts_with("source_filename = \"blood\"\n")
                                        && !ir.lines().any(|line| line.starts_with("define "))
                                }))
                    }) =>
            {
                continue;
            }
            // `BLOOD_CPU=-mavx2`. Options such as -mno-red-zone or -mcmodel
            // change code in ways the IR does not say.
            s if s.strip_prefix("-m").is_some_and(|name| {
                let feature = match name.strip_prefix("no-") {
                    Some(name) => format!("-{name}"),
                    None => format!("+{name}"),
                };
                lists_feature(&feature)
            }) =>
            {
                continue;
            }
            _ => {
                return Err(io::Error::other(format!(
                    "unsupported Blood IR option {flag}"
                )));
            }
        };
        if level.replace(opt).is_some() {
            return Err(io::Error::other("conflicting Blood optimization levels"));
        }
    }
    level.ok_or_else(|| io::Error::other("missing Blood optimization level"))
}

#[cfg(test)]
fn compile_executable(
    ir: &str,
    level: u8,
    size: OptSize,
    embed: bool,
    pgo: forge::PgoMode,
) -> Result<(crate::ir_front_end::Compiled, forge::CompileStats), String> {
    compile_blood(ir, level, size, embed, pgo, false)
}

fn compile_blood(
    ir: &str,
    level: u8,
    size: OptSize,
    embed: bool,
    pgo: forge::PgoMode,
    pic_tls: bool,
) -> Result<(crate::ir_front_end::Compiled, forge::CompileStats), String> {
    // Static libraries may link into either a host executable or a shared
    // library, so they require general-dynamic PIC TLS. Executables use the
    // static TLS block and immediate binding.
    let tls = if pic_tls {
        forge::TlsOptions::default()
    } else {
        forge::TlsOptions::executable()
    };
    compile_profiled(SourceLang::Blood, ir, level, size, embed, pgo, tls)
}

impl Config {
    /// Where the programs of `blood run` go: they last as long as Blood's
    /// launchers for them.
    fn state<'a>(&'a self, dir: &'a Path) -> &'a Path {
        self.state.as_deref().unwrap_or(dir)
    }

    fn by(&self) -> &'static str {
        producer(self.forge)
    }

    fn key(&self, flags: &[String], ir: &str) -> Option<String> {
        let mut h = Hasher::derive_key("forge store v2 blood object");
        h.field(self.identity.as_ref()?);
        h.field([self.forge as u8, self.embed as u8, self.pic_tls as u8]);
        h.field(serde_json::to_vec(&self.pgo).ok()?);
        let mut flags = flags.iter().map(String::as_str);
        while let Some(flag) = flags.next() {
            h.field(flag);
            if let Some(root) = sysroot(flag, &mut flags).ok()? {
                // The explicit SDK can differ from Clang's default. Include
                // its path and release even if there is no private database.
                crate::native_cache::xcode_sdk_identity(root, &mut h)?;
            }
        }
        h.field(ir);
        Some(h.hex())
    }

    /// Compile support IR without counting it as application code. The shared
    /// runtime has no target lines. Blood supplies its ABI on the command line.
    fn support_object(
        &self,
        dest: &Path,
        mut ir: String,
        flags: &[String],
    ) -> io::Result<Option<i32>> {
        const TRIPLE: &str = "--target=x86_64-unknown-linux-gnu";
        if !flags.iter().any(|s| s == TRIPLE) || !ir.starts_with("source_filename = \"blood\"\n") {
            return Ok(None);
        }
        if ir.starts_with("source_filename = \"blood\"\n; Shared per-unit runtime\n")
            && !ir.lines().any(|s| s.starts_with("target "))
        {
            ir.insert_str(0, "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128\"\n\
                target triple = \"x86_64-unknown-linux-gnu\"\n");
        }
        let cache = self.key(flags, &ir).and_then(|key| {
            let mut h = Hasher::derive_key("forge store v2 blood support");
            h.field(key);
            Some((Store::open(&self.store).ok()?, h.hex()))
        });
        if let Some((store, key)) = &cache
            && let Some((by, _)) = OBJECTS.restore(store, key, dest)
            && by == "Forge support"
        {
            if let Some(state) = &self.state {
                reuse::attest(state, &hash::hex_of(&fs::read(dest)?), &by)?;
            }
            return Ok(Some(0));
        }
        let Ok((opt @ 1..=3, size)) = level(flags, &ir) else {
            return Ok(None);
        };
        let pic_tls = self.pic_tls;
        let made = match guarded(timeout(), move || {
            compile_blood(&ir, opt, size, false, forge::PgoMode::Off, pic_tls)
                .map(|(made, _)| made)
        }) {
            Ok(made) => made,
            Err(Failure::Stopped(status)) => return Ok(Some(exit_code(status))),
            Err(Failure::Refused { .. }) => return Ok(None),
        };
        write_object(dest, &made.object)?;
        if let Some(state) = &self.state {
            reuse::attest(state, &hash::hex_of(&made.object), "Forge support")?;
        }
        if let Some((store, key)) = cache {
            let _ = OBJECTS.put(&store, &key, &made.object, "Forge support", &[]);
        }
        Ok(Some(0))
    }

    fn record(
        &self,
        dir: &Path,
        by: &str,
        name: &str,
        bytes: &[u8],
        action: &str,
    ) -> io::Result<()> {
        let digest = hash::hex_of(bytes);
        if let Some(state) = &self.state {
            reuse::attest(state, &digest, by)?;
        }
        let path = dir.join(format!("object-{digest}"));
        let line = format!("{by} {action} {name} object={digest}");
        if self.pic_tls {
            let symbols = application_definitions(bytes)?;
            fs::write(path, serde_json::to_vec(&(name, by, line, symbols))?)
        } else {
            fs::write(path, line)
        }
    }

    // Only retry a compiler job, never a link or the user's program. Keep
    // these objects out of the Forge object store and strict databases.
    fn native(
        &self,
        dir: &Path,
        mut clang: Command,
        dest: &Path,
        name: &str,
        reason: &str,
    ) -> io::Result<i32> {
        let status = spawn_and_wait(&mut clang)?;
        if status.success() {
            let action = format!("compiled (fallback) [{reason}]");
            self.record(dir, "Clang", name, &fs::read(dest)?, &action)?;
        }
        Ok(exit_code(status))
    }

    #[allow(clippy::too_many_arguments)]
    fn object(
        &self,
        dir: &Path,
        mut clang: Command,
        dest: &Path,
        name: &str,
        ir: String,
        flags: &[String],
        (level, size): (u8, OptSize),
    ) -> io::Result<i32> {
        let by = self.by();
        let cache = self
            .key(flags, &ir)
            .and_then(|key| Some((Store::open(&self.store).ok()?, key)));
        if let Some((store, key)) = &cache
            && let Some((producer, said)) = OBJECTS.restore(store, key, dest)
            && producer == by
        {
            io::stderr().write_all(&said)?;
            self.record(dir, by, name, &fs::read(dest)?, "store hit")?;
            return Ok(0);
        }

        let (bytes, said, action) = if self.forge {
            // The common payload format encodes optimized levels 1..3.
            let embed = self.embed && level != 0;
            let pgo = self.pgo.mode(dir)?;
            let pic_tls = self.pic_tls;
            let (made, stats) = match guarded(timeout(), move || {
                compile_blood(&ir, level, size, embed, pgo, pic_tls)
            }) {
                Ok(made) => made,
                Err(Failure::Stopped(status)) => return Ok(exit_code(status)),
                Err(Failure::Refused { reason, .. })
                    if self.automatic
                        || (self.pic_tls
                            && (reason.contains("returns-twice: call to _setjmp")
                                || reason.contains("returns-twice: call to setjmp"))) =>
                {
                    return self.native(dir, clang, dest, name, &reason);
                }
                Err(Failure::Refused { reason, .. }) => {
                    return Err(io::Error::other(format!("cannot compile {name}: {reason}")));
                }
            };
            let report = self.pgo.report(&stats)?;
            write_object(dest, &made.object)?;
            let action = format!(
                "compiled {} functions, {} IR bytes{report}",
                made.functions, made.payload
            );
            (made.object, Vec::new(), action)
        } else {
            let result = output(&mut clang)?;
            io::stdout().write_all(&result.stdout)?;
            io::stderr().write_all(&result.stderr)?;
            if !result.status.success() {
                return Ok(exit_code(result.status));
            }
            (fs::read(dest)?, result.stderr, "compiled".into())
        };
        let stored = cache.is_some_and(|(store, key)| {
            OBJECTS
                .put(&store, &key, &bytes, by, &said)
                .unwrap_or(false)
        });
        self.record(
            dir,
            by,
            name,
            &bytes,
            &format!("{action} ({})", if stored { "stored" } else { "uncached" }),
        )?;
        Ok(0)
    }
}

fn link(
    config: &Config,
    dir: &Path,
    mut command: Command,
    dest: &str,
    response: Option<Response<'_>>,
    flags: &[String],
) -> io::Result<i32> {
    use reuse::unchanged::{objects as linked, system};
    let paths = link_objects(response.as_ref(), flags)?;
    let inputs = response.map(|r| r.inputs);
    let recipe = config
        .support
        .then(|| linked::recipe(inputs, flags))
        .flatten();
    let mut batch = (recipe.is_some() && config.imports).then(lto::Batch::default);
    let mut covered = BTreeSet::new();
    let (mut receipt, objects) = verify_link(config, dir, &paths, &mut batch, &mut covered)?;
    let mut replacements = BTreeMap::new();
    if let Some((_, inputs_to_link)) = recipe {
        if let Some(changes) = batch.and_then(|b| b.stage(dir))
            && let Some(updated) =
                changes.command(&command, inputs_to_link, flags, inputs.is_none(), dest)
        {
            command = updated;
            replacements = changes.files;
            receipt.push_str(&changes.report);
        }
        linked::separate_code(&mut command, inputs.is_none());
    }
    if inputs.is_none() {
        receipt.push_str("\nlinked via direct LLD");
    }
    if let (Some(state), None) = (&config.state, &config.runner) {
        reuse::relink(state)?;
    }
    let workspace = dir.join(system::ENABLED).is_file();
    let audit = (workspace
        && inputs.is_none()
        && recipe.is_some_and(|(_, files)| system::covered(dir, dest, files, &covered).is_some()))
    .then(|| {
        command.arg(format!(
            "--dependency-file={}",
            dir.join(system::DEPFILE).display()
        ));
        std::time::SystemTime::now()
    });
    // Verification precedes the link. Only the optional index can
    // overlap it, and the parent publishes it only after success.
    let status = crate::ir_front_end::spawn_and_wait_with(&mut command, || {
        if !workspace
            && let Some((thread_libs, paths)) = recipe
            && dir.join("diagnostics").is_file()
        {
            let _ = linked::record(dir, thread_libs, paths, &replacements);
        }
    })?;
    if status.success() {
        if abandoned(dir) {
            return Err(io::Error::other("Forge was killed, its link is dropped"));
        }
        if let (Some(start), Some((_, paths))) = (audit, recipe) {
            let _ = system::record(dir, start, dest, flags, paths, &replacements);
        }
        if recipe.is_some() && linked::layout(Path::new(dest)).is_some() {
            receipt.push_str("\ncoalesced adjacent ELF loads");
        }
        if let Some(runner) = &config.runner {
            // Both the run database and the staging directories are
            // private. Never publish this launcher as a build product.
            let state = config.state(dir);
            let image = run_image([dir, state], dest)?;
            reuse::install_program(state, &runner.path, &image, &objects)?;
        } else if config.state.is_some() {
            reuse::linked(dir, Path::new(dest), &objects)?;
        }
        fs::write(dir.join("linked"), receipt)?;
    }
    Ok(exit_code(status))
}

fn definitions<'a>(obj: &object::File<'a>) -> impl Iterator<Item = &'a str> {
    let macho = obj.format() == object::BinaryFormat::MachO;
    obj.symbols()
        .filter(|s| s.is_definition())
        .filter_map(move |s| {
            let name = s.name().ok()?;
            Some(if macho {
                name.strip_prefix('_').unwrap_or(name)
            } else {
                name
            })
        })
}

/// Blood stages the standard library as `libblood_std-<BLAKE3>.a`.
/// Check the contents too. Archive members are selected by the linker,
/// so they can neither attest to nor hide an application definition.
fn check_standard_archive(input: &str) -> io::Result<()> {
    let invalid = || unsupported_input(input);
    let digest = Path::new(input)
        .file_stem()
        .and_then(OsStr::to_str)
        .and_then(|name| name.strip_prefix("libblood_std-"))
        .filter(|digest| digest.len() == 64)
        .ok_or_else(invalid)?;
    let bytes = fs::read(input)?;
    if !hash::matches(&bytes, digest) {
        return Err(invalid());
    }
    let archive = object::read::archive::ArchiveFile::parse(&*bytes).map_err(|_| invalid())?;
    if archive.is_thin() {
        return Err(invalid());
    }
    let mut standard = false;
    for member in archive.members() {
        let data = member
            .and_then(|m| m.data(&*bytes))
            .map_err(|_| invalid())?;
        let obj = object::File::parse(data).map_err(|_| invalid())?;
        for name in definitions(&obj) {
            // Blood 0.0.25 also ships std/cli in this archive. Its namespace
            // is cli, which still counts as application code in a loose object.
            if application_symbol(name) && !name.starts_with("blood$cli.") {
                return Err(invalid());
            }
            standard |= name.starts_with("blood$std.");
        }
    }
    if !standard {
        return Err(invalid());
    }
    Ok(())
}

/// All application objects on the link line must come from this build or, by
/// digest, from an earlier one in the same state. All those of this build
/// must be there. A support object (even one defining C main) cannot attest
/// to a Blood application. A cache hit must satisfy the same check as a miss.
fn verify_link<'a>(
    config: &Config,
    dir: &Path,
    paths: &[&'a str],
    batch: &mut Option<lto::Batch>,
    covered: &mut BTreeSet<&'a str>,
) -> io::Result<(String, Members)> {
    let mut expected = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(hash) = entry.file_name().to_string_lossy().strip_prefix("object-") {
            expected.insert(hash.to_owned(), fs::read_to_string(entry.path())?);
        }
    }
    let mut lines = Vec::new();
    let mut objects = Members::new();
    for &input in paths {
        let bytes = fs::read(input)?;
        let obj = object::File::parse(&*bytes).map_err(io::Error::other)?;
        let digest = hash::hex_of(&bytes);
        let state = config.state.as_deref();
        let Some(name) = definitions(&obj).find(|name| application_symbol(name)) else {
            // A native object retained by Blood need not queue a compiler
            // job this time. Require actual support IR provenance.
            if state.and_then(|s| reuse::attested(s, &digest)).as_deref() == Some("Forge support") {
                covered.insert(input);
            }
            continue;
        };
        let by = if let Some(line) = expected.remove(&digest) {
            let by = if line.starts_with("Clang ") {
                "Clang"
            } else {
                "Forge"
            };
            lines.push(line);
            by.to_owned()
        } else if let Some(by) = state.and_then(|state| reuse::attested(state, &digest))
            && (by == config.by() || (config.automatic && by == "Clang"))
        {
            lines.push(retained_object(&by, name, &digest));
            by
        } else {
            let why = format!("unverified Blood application object {input} defines {name}");
            if let Some(state) = state {
                reuse::reject(dir, state, Path::new(input), &why)?;
            }
            return Err(io::Error::other(why));
        };
        let forge = by == "Forge";
        covered.insert(input);
        objects.push((name.to_owned(), digest, by));
        if let Some(units) = batch
            && (!forge || !units.add(input, bytes))
        {
            *batch = None;
        }
    }
    if lines.is_empty() || !expected.is_empty() {
        return Err(io::Error::other(
            "Blood link did not consume the expected application objects",
        ));
    }
    lines.push(format!(
        "verified {} application object(s) at Blood's native link",
        lines.len()
    ));
    Ok((lines.join("\n"), objects))
}

fn application_definitions(bytes: &[u8]) -> io::Result<Vec<String>> {
    let obj = object::File::parse(bytes).map_err(io::Error::other)?;
    Ok(definitions(&obj)
        .filter(|name| application_symbol(name))
        .map(str::to_owned)
        .collect())
}

/// Blood archives loose objects directly, or combines them with ld -r when
/// --rt-prefix is active. Only the latter loses the original member digests.
fn archive_definitions(bytes: &[u8]) -> io::Result<BTreeMap<String, Option<String>>> {
    let archive = object::read::archive::ArchiveFile::parse(bytes).map_err(io::Error::other)?;
    if archive.is_thin() {
        return Err(io::Error::other("thin archive"));
    }
    let mut members = archive.members().peekable();
    let mut symbols = BTreeMap::new();
    let mut first = true;
    while let Some(member) = members.next() {
        let member = member.map_err(io::Error::other)?;
        let data = member.data(bytes).map_err(io::Error::other)?;
        let names = application_definitions(data)?;
        let prelinked = first && members.peek().is_none() && member.name() == b"prelink.o";
        first = false;
        if names.is_empty() {
            continue;
        }
        let digest = (!prelinked).then(|| hash::hex_of(data));
        for name in names {
            if symbols.insert(name, digest.clone()).is_some() {
                return Err(io::Error::other("duplicate Blood application definition"));
            }
        }
    }
    if first {
        return Err(io::Error::other("empty archive"));
    }
    Ok(symbols)
}

/// A changed shard replaces its former definitions. A removed shard has no
/// definitions left in the archive and must disappear from the next receipt.
fn cover_shard(
    remaining: &mut BTreeMap<String, Option<String>>,
    symbols: &[String],
    digest: &str,
) -> bool {
    !symbols.is_empty()
        && symbols.iter().all(|symbol| {
            remaining
                .remove(symbol)
                .is_some_and(|member| member.is_none_or(|d| d == digest))
        })
}

/// Blood invokes the archiver directly, so reconcile the finished archive
/// with this attempt and the preceding product of the same command.
pub(super) fn verify_staticlib(
    dir: &Path,
    state: Option<&State>,
    out: &Path,
    previous: Option<fs::Metadata>,
    mode: Mode,
) -> io::Result<Result<String, String>> {
    use std::os::unix::fs::MetadataExt as _;

    let Ok(md) = fs::symlink_metadata(out) else {
        return Ok(Err(format!(
            "Blood staticlib output {} is missing",
            out.display()
        )));
    };
    if !md.is_file() {
        return Ok(Err(format!(
            "Blood staticlib output {} is not a regular file",
            out.display()
        )));
    }
    let mut fresh = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(digest) = entry.file_name().to_string_lossy().strip_prefix("object-") {
            let shard: (String, String, String, Vec<String>) =
                serde_json::from_slice(&fs::read(entry.path())?)?;
            fresh.insert(digest.to_owned(), shard);
        }
    }
    if fresh.is_empty()
        && let Some(objects) = state.and_then(|s| s.retained_archive(out))
    {
        return Ok(Ok(retained(&objects, Link::StaticLib)));
    }
    let bytes = fs::read(out)?;
    let mut remaining = match archive_definitions(&bytes) {
        Ok(symbols) => symbols,
        Err(e) => {
            return Ok(Err(format!(
                "Blood staticlib output {} is not a valid non-thin archive: {e}",
                out.display()
            )));
        }
    };
    // A file left in place must have matched the full receipt above. Only a
    // newly published archive can be reconciled entirely from retained shards.
    if fresh.is_empty()
        && (remaining.is_empty()
            || previous.is_some_and(|p| p.dev() == md.dev() && p.ino() == md.ino()))
    {
        return Ok(Err(format!(
            "no verified application objects reached Blood's staticlib (mode {})",
            mode.name()
        )));
    }
    let mut lines = Vec::new();
    let mut objects = Members::new();
    let mut shards = reuse::ShardSymbols::new();
    for (digest, (name, by, line, symbols)) in fresh {
        if !cover_shard(&mut remaining, &symbols, &digest) {
            return Ok(Err(format!(
                "Blood staticlib did not consume the expected object {name}"
            )));
        }
        shards.insert(digest.clone(), symbols);
        objects.push((name, digest, by));
        lines.push(line);
    }
    if !remaining.is_empty()
        && let Some((previous, mut definitions)) = state.and_then(|s| s.archive_inputs(out))
    {
        for (name, digest, by) in previous {
            let Some(symbols) = definitions.remove(&digest) else {
                continue;
            };
            if !symbols.iter().any(|sym| remaining.contains_key(sym)) {
                continue;
            }
            if !cover_shard(&mut remaining, &symbols, &digest) {
                return Ok(Err(format!(
                    "incomplete retained Blood staticlib object {name}"
                )));
            }
            lines.push(retained_object(&by, &name, &digest));
            shards.insert(digest.clone(), symbols);
            objects.push((name, digest, by));
        }
    }
    if let Some((name, _)) = remaining.first_key_value() {
        return Ok(Err(format!("unverified Blood staticlib definition {name}")));
    }
    if state.is_some() {
        reuse::record_archive(dir, out, &hash::hex_of(&bytes), md.mode(), &objects, shards)?;
    }
    lines.push(format!(
        "verified {} application object(s) for Blood staticlib",
        lines.len()
    ));
    Ok(Ok(lines.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn a_long_path_selects_the_same_clang_as_a_short_one() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let temp = PrivateDir::new("discovery").unwrap();
        let root = temp.path();
        let driver = |dir: &str, name: &str, mode: u32| {
            let file = root.join(dir).join(name);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, "").unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(mode)).unwrap();
            file
        };
        driver("old", "clang-9", 0o755);
        driver("shadow", "clang-21", 0o644);
        for name in ["clang-", "clang-023", "clang-+23", "clang-23.exe", "clang-cpp-23"] {
            driver("shadow", name, 0o755);
        }
        fs::create_dir(root.join("shadow/clang-22")).unwrap();
        let chosen = driver("first", "clang-21", 0o755);
        driver("second", "clang-21", 0o755);
        symlink(root.join("first"), root.join("alias")).unwrap();
        let fill = |count: usize| {
            let missing = (0..count).map(|i| root.join(format!("missing {i}")));
            let real = ["old", "shadow", "first", "alias", "second", "first", "late"];
            let dirs = missing.chain(real.map(|dir| root.join(dir)));
            std::env::join_paths(dirs).unwrap()
        };
        let paths = [fill(0), fill(50)];
        for path in &paths {
            assert_eq!(newest_clang(path).as_ref(), Some(&chosen));
        }
        // Nothing is kept between two searches.
        let new = driver("late", "clang-22", 0o755);
        for path in &paths {
            assert_eq!(newest_clang(path).as_ref(), Some(&new));
        }
        fs::set_permissions(&new, fs::Permissions::from_mode(0o644)).unwrap();
        for path in &paths {
            assert_eq!(newest_clang(path).as_ref(), Some(&chosen));
        }
        assert_eq!(newest_clang(root.join("shadow").as_os_str()), None);
    }

    #[test]
    fn descriptor_exhaustion_retries_the_first_clang_in_path() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let temp = PrivateDir::new("discovery").unwrap();
        let dirs = ["first", "second"].map(|name| temp.path().join(name));
        for dir in &dirs {
            fs::create_dir(dir).unwrap();
            symlink("/bin/sh", dir.join("clang-23")).unwrap();
        }
        let caller = std::thread::current().id();
        for errno in [libc::EMFILE, libc::ENFILE, libc::EAGAIN] {
            let attempts = AtomicUsize::new(0);
            let begun = Instant::now() - Duration::from_secs(1);
            let chosen = select_clang(begun, &dirs, |dir| {
                if dir == dirs[0] {
                    if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                        return Err(io::Error::from_raw_os_error(errno));
                    }
                    assert_eq!(std::thread::current().id(), caller);
                }
                fs::read_dir(dir)
            });
            assert_eq!(chosen, Some(dirs[0].join("clang-23")));
            assert_eq!(attempts.load(Ordering::Relaxed), 2);

            let persistent = select_clang(begun, &dirs, |dir| {
                if dir == dirs[0] {
                    return Err(io::Error::from_raw_os_error(errno));
                }
                fs::read_dir(dir)
            });
            assert_eq!(persistent, None, "persistent errno {errno}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cpu_probe_is_private_to_one_attempt_and_one_exact_command() {
        let scratch = PrivateDir::new("probe-test").unwrap();
        let dir = scratch.path();
        let compiler = std::env::current_exe().unwrap();
        let mut args: Vec<_> = "-march=native --target=x86_64-unknown-linux-gnu -E -x c - -###"
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        assert!(native_probe(dir, &compiler, &args).is_none());
        fs::write(dir.join("diagnostics"), "").unwrap();
        let key = native_probe(dir, &compiler, &args).unwrap();
        assert_eq!(key.parent(), Some(dir));
        let script = dir.join("driver");
        fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
        assert!(native_probe(dir, &script, &args).is_none());
        args.pop();
        assert!(native_probe(dir, &compiler, &args).is_none());
        args.push("-###".into());
        args.push("-v".into());
        assert!(native_probe(dir, &compiler, &args).is_none());
    }

    #[test]
    fn executable_tls_uses_the_static_block_for_definitions_and_imports() {
        use object::{ObjectSection, RelocationFlags, elf};

        let ir = r#"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@owned = hidden thread_local(initialexec) global i64 0, align 8
@other = external thread_local(initialexec) global i64, align 8
define i64 @read_both() {
  %a = load i64, ptr @owned, align 8
  %b = load i64, ptr @other, align 8
  %sum = add i64 %a, %b
  ret i64 %sum
}
"#;
        let relocations = |bytes: &[u8]| {
            let obj = object::File::parse(bytes).unwrap();
            obj.sections()
                .flat_map(|section| section.relocations())
                .filter_map(|(_, r)| match r.flags() {
                    RelocationFlags::Elf { r_type } => Some(r_type),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let shared = crate::ir_front_end::compile(SourceLang::Blood, ir, 2, OptSize::None, false)
            .unwrap();
        assert!(relocations(&shared.object).contains(&elf::R_X86_64_TLSGD));
        for embed in [false, true] {
            let (made, _) = compile_blood(ir, 2, OptSize::None, embed, forge::PgoMode::Off, false)
                .unwrap();
            let types = relocations(&made.object);
            assert!(types.contains(&elf::R_X86_64_TPOFF32), "{types:?}");
            assert!(types.contains(&elf::R_X86_64_GOTTPOFF), "{types:?}");
            assert!(!types.contains(&elf::R_X86_64_TLSGD), "{types:?}");
        }
        let (pic, _) =
            compile_blood(ir, 2, OptSize::None, false, forge::PgoMode::Off, true).unwrap();
        let pic_types = relocations(&pic.object);
        assert!(pic_types.contains(&elf::R_X86_64_TLSGD), "{pic_types:?}");
        assert!(!pic_types.contains(&elf::R_X86_64_TPOFF32), "{pic_types:?}");
    }

    #[test]
    fn only_owned_application_definitions_count() {
        let support = "declare hidden void @blood$pkg.main$id()\n\
            define i32 @main() {\n\
            define hidden void @__blood_rt() {\n\
            define hidden fastcc void @blood$std.io$id() {\n\
            define internal void @blood$priv._own.id$hash() {\n\
            define hidden void @blood$priv.bytes.std.io$id() {\n\
            define available_externally void @blood$pkg.f$id() {\n\
            define weak_odr void @blood$pkg.g$id() {\n";
        assert_eq!(application(support), None);
        assert!(application_symbol("blood$priv.math.counter_calc.helper$id"));
        assert_eq!(
            application(&format!(
                "{support}define hidden fastcc void @blood$pkg.main$id() {{"
            )),
            Some("blood$pkg.main$id")
        );
    }

    #[test]
    fn processor_options_must_be_in_the_ir() {
        let ir = "attributes #0 = { nounwind \"target-cpu\"=\"znver4\" \"target-features\"=\"+avx2,-xop\" }\n\
            attributes #1 = { \"target-features\"=\"+avx2,-xop,+aes\" }\n\
            attributes #2 = { cold }\n";
        let accepts = |ir: &str, flags: &str| {
            let flags: Vec<_> = flags.split(' ').map(str::to_owned).collect();
            level(&flags, ir).is_ok_and(|l| matches!(l, (3, OptSize::None)))
        };
        let data = "source_filename = \"blood\"\n@data = constant i32 1\n";
        let feature = "-O3 -Xclang -target-feature -Xclang +avx2";
        assert!(accepts(data, feature));
        assert!(!accepts(data, "-O3 -mno-red-zone"));
        assert!(!accepts(
            &format!("{data}define void @f() {{ ret void }}"),
            feature
        ));
        assert!(accepts(ir, "-O3 -march=znver4 -fPIC"));
        assert!(accepts(ir, "-O3 -mavx2 -mno-xop"));
        assert!(accepts(
            ir,
            "-Xclang -target-feature -Xclang +avx2 -Xclang -target-feature -Xclang -xop -O3"
        ));
        // In one list only, in none, of the other sign or no feature at all.
        for flags in [
            "-O3 -maes",
            "-O3 -mfma",
            "-O3 -mxop",
            "-O3 -mno-avx2",
            "-O3 -mno-red-zone",
            "-O3 -mcmodel=large",
            "-O3 -m",
            "-O3 -Xclang -target-feature -Xclang +fma",
            "-O3 -Xclang -target-feature -Xclang",
            "-O3 -Xclang -disable-llvm-passes",
            "-O3 -Xclang",
        ] {
            assert!(!accepts(ir, flags), "{flags}");
        }
        assert!(!accepts("attributes #0 = { cold }\n", "-O3 -mavx2"));
    }

    fn config() -> Config {
        Config {
            direct: None,
            clang: "clang".into(),
            forge: true,
            automatic: false,
            support: false,
            imports: false,
            embed: true,
            pic_tls: false,
            store: "s".into(),
            identity: Some("a".into()),
            runner: None,
            state: None,
            lock: None,
            pgo: Pgo::Off,
        }
    }

    #[test]
    fn reproducible_compilation_directories_stay_in_the_object_key() {
        let flags = ["-O3".into(), "-ffile-compilation-dir=.".into(), "-fdebug-compilation-dir=.".into()];
        assert_eq!(level(&flags, "").unwrap(), (3, OptSize::None));
        let cfg = config();
        let key = cfg.key(&flags, "").unwrap();
        for index in [1, 2] {
            let mut changed = flags.to_vec();
            changed[index].push_str("/other");
            assert!(level(&changed, "").is_err());
            changed.remove(index);
            assert_ne!(key, cfg.key(&changed, "").unwrap());
        }
    }

    #[test]
    fn joined_sysroot_preserves_the_optimization_level() {
        for flag in ["-isysroot/Mac OS.sdk", "--sysroot=/Mac OS.sdk"] {
            let flags = [flag.to_owned(), "-Os".into()];
            assert_eq!(level(&flags, "").unwrap(), (2, OptSize::Size));
        }
    }

    #[test]
    fn separate_sysroot_consumes_one_absolute_path() {
        for flag in ["-isysroot", "--sysroot"] {
            let flags = ["-O3".into(), flag.to_owned(), "/Mac OS.sdk".into()];
            assert_eq!(level(&flags, "").unwrap(), (3, OptSize::None));
        }
        for args in [
            "-O2 -isysroot",
            "-O2 --sysroot=",
            "-O2 -isysroot -g",
            "-O2 --sysroot @extra.rsp",
            "-O2 -isysrootrelative",
            "-O2 --sysroot=../sdk",
            "-O2 -isysroot/sdk -flto",
            "-O2 -isysroot/sdk --sysroot=/other",
        ] {
            let flags: Vec<_> = args.split(' ').map(str::to_owned).collect();
            assert!(level(&flags, "").is_err(), "{args}");
        }
    }

    #[test]
    fn sysroot_identity_tracks_the_sdk_even_at_the_same_path() {
        let scratch = PrivateDir::new("blood-sdk").unwrap();
        let a = scratch.path().join("A.sdk");
        let b = scratch.path().join("B.sdk");
        for sdk in [&a, &b] {
            fs::create_dir(sdk).unwrap();
            fs::write(sdk.join("SDKSettings.json"), "one").unwrap();
        }
        let flags = |sdk: &Path| {
            let path = sdk.to_str().unwrap();
            [
                vec!["-O2".into(), format!("-isysroot{path}")],
                vec!["-O2".into(), "-isysroot".into(), path.into()],
                vec!["-O2".into(), format!("--sysroot={path}")],
                vec!["-O2".into(), "--sysroot".into(), path.into()],
            ]
        };
        let settings = a.join("SDKSettings.json");
        for forge in [true, false] {
            let c = Config { forge, ..config() };
            for (left, right) in flags(&a).into_iter().zip(flags(&b)) {
                fs::write(&settings, "one").unwrap();
                let first = c.key(&left, "ir").unwrap();
                assert_eq!(first, c.key(&left, "ir").unwrap());
                assert_ne!(first, c.key(&right, "ir").unwrap());
                fs::write(&settings, "two").unwrap();
                assert_ne!(first, c.key(&left, "ir").unwrap());
                fs::remove_file(&settings).unwrap();
                assert!(c.key(&left, "ir").is_none());
            }
        }
    }

    fn link_object(name: &str) -> Vec<u8> {
        let ir = format!(
            r#"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-apple-darwin"
define i32 @{name}() {{
  ret i32 1
}}
"#
        );
        compile_blood(&ir, 2, OptSize::None, false, forge::PgoMode::Off, false)
            .unwrap()
            .0
            .object
    }

    fn expected_object(dir: &Path) -> String {
        let c = Config {
            clang: "/usr/bin/true".into(),
            ..config()
        };
        fs::write(dir.join("config.json"), serde_json::to_vec(&c).unwrap()).unwrap();
        let name = "blood$pkg.main$id";
        let bytes = link_object(name);
        c.record(dir, "Forge", name, &bytes, "compiled").unwrap();
        let path = dir.join("expected.o");
        fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().to_owned()
    }

    fn link_job(dir: &Path, sdk: bool, response: &str, flags: &[&str]) -> io::Result<i32> {
        let file = dir.join("objects.rsp");
        fs::write(&file, response).unwrap();
        let mut args = Vec::new();
        if sdk {
            args.push("-isysroot/sdk".into());
        }
        args.extend([format!("@{}", file.display()), "-o".into(), "app".into()]);
        args.extend(flags.iter().map(|s| s.to_string()));
        job(dir, &args, false)
    }

    #[test]
    fn link_driver_excludes_the_deployment_target_from_the_receipt() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        let flags = [
            "--target=arm64-apple-macosx15.0",
            "-target",
            "arm64-apple-macosx14.2.1",
            "-Wl,-dead_strip",
        ];
        assert_eq!(
            link_job(dir, false, &format!("'{app}'"), &flags).unwrap(),
            0
        );
        let receipt = fs::read_to_string(dir.join("linked")).unwrap();
        assert!(receipt.contains("verified 1 application object"));
        assert!(!receipt.contains(flags[2]));
    }

    #[test]
    fn link_driver_rejects_missing_or_invalid_targets() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        let rsp = format!("'{app}'");
        assert!(link_job(dir, false, &rsp, &["-target"]).is_err());
        for value in [
            "",
            "-lm",
            "@nested.rsp",
            &app,
            "invalid",
            "arm64",
            "arm64-apple-macosx14.bad",
        ] {
            assert!(
                link_job(dir, false, &rsp, &["-target", value]).is_err(),
                "{value}"
            );
        }
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn link_driver_accepts_elf_relocations() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        let flags = ["--target=x86_64-unknown-linux-gnu", "-Wl,--emit-relocs"];
        assert_eq!(
            link_job(dir, false, &format!("'{app}'"), &flags).unwrap(),
            0
        );
    }

    #[test]
    fn link_driver_limits_relocations_to_the_exact_elf_option() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let rsp = format!("'{}'", expected_object(dir));
        for flag in ["-Wl,--autre", "-Wl,--emit-relocs,extra.o"] {
            assert!(link_job(dir, false, &rsp, &[flag]).is_err(), "{flag}");
        }
        assert!(link_job(dir, true, &rsp, &["-Wl,--emit-relocs"]).is_err());
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn link_inputs_exclude_the_framework_operand() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        for sdk in [true, false] {
            let err = link_job(dir, sdk, "", &["-framework", &app]).unwrap_err();
            assert!(err.to_string().contains("did not consume"), "{err}");
            assert!(!dir.join("linked").exists());
        }
        assert_eq!(
            link_job(dir, true, "", &["-framework", "Kit.o", &app]).unwrap(),
            0
        );
    }

    #[test]
    fn link_inputs_exclude_joined_and_separate_search_paths() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        for sdk in [true, false] {
            for option in ["-F", "-L"] {
                let joined = format!("{option}/dir.o");
                for flags in [&[joined.as_str()][..], &[option, "/dir.o"]] {
                    assert_eq!(link_job(dir, sdk, &format!("'{app}'"), flags).unwrap(), 0);
                }
                let err = link_job(dir, sdk, "", &[option, &app]).unwrap_err();
                assert!(err.to_string().contains("did not consume"), "{err}");
            }
        }
    }

    #[test]
    fn link_inputs_reject_lazy_options_before_library_names() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        for sdk in [true, false] {
            for option in ["-lazy_framework", "-lazy_library", "-load", "-load_hidden", "-lto_library"] {
                for flags in [&[option, &app][..], &["-l", &option[2..], &app]] {
                    let err = link_job(dir, sdk, "", flags).unwrap_err();
                    assert!(err.to_string().contains("unrecognized Blood link"), "{err}");
                }
            }
        }
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn link_inputs_reject_missing_and_indirect_operands() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        for sdk in [false, true] {
            for option in ["-framework", "-F", "-L"] {
                for flags in [
                    &[option][..],
                    &[option, ""],
                    &[option, "-lm"],
                    &[option, "@nested"],
                ] {
                    assert!(
                        link_job(dir, sdk, &format!("'{app}'"), flags).is_err(),
                        "{flags:?}"
                    );
                }
            }
            for option in ["-Xlinker", "-Wl,-framework", "-Wl,@nested.rsp"] {
                assert!(link_job(dir, sdk, "", &[option, &app]).is_err());
            }
            assert!(link_job(dir, sdk, &format!("-framework '{app}'"), &[]).is_err());
        }
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn link_inputs_exclude_direct_linker_operands() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        let direct = |args: &[&str]| {
            let flags: Vec<_> = args.iter().map(|arg| arg.to_string()).collect();
            link(
                &config(),
                dir,
                Command::new("/usr/bin/true"),
                "app",
                None,
                &flags,
            )
        };
        for option in [
            "-dynamic-linker",
            "-z",
            "-L",
            "--entry",
            "-Map",
            "--threads",
            "--threads=1.o",
        ] {
            assert!(
                direct(&[option, &app, "--no-dependent-libraries"]).is_err(),
                "{option}"
            );
            assert!(!dir.join("linked").exists());
        }
        let plan = [
            "--rsp-quoting=posix", "--hash-style=gnu", "--build-id", "--eh-frame-hdr",
            "-m", "elf_x86_64", "-pie", "-dynamic-linker", "/lib/ld.so", "--threads=1", "-L/lib",
            &app, "--no-dependent-libraries", "--gc-sections", "--build-id=none",
            "-z", "relro", "-z", "now", "--push-state", "--as-needed", "-lm",
            "-ldl", "-lpthread", "--pop-state", "--icf=safe", "-z", "pack-relative-relocs",
            "-s", "-lgcc", "--as-needed", "-lgcc_s", "--no-as-needed", "-lc",
        ];
        assert_eq!(direct(&plan).unwrap(), 0);
    }

    #[test]
    fn link_inputs_reject_unknown_archives() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        for sdk in [true, false] {
            for (rsp, flags) in [("other.a", &[app.as_str()][..]), ("", &[&app, "other.a"])] {
                let err = link_job(dir, sdk, rsp, flags).unwrap_err();
                assert!(
                    err.to_string().contains("unsupported Blood link input"),
                    "{err}"
                );
            }
        }
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn link_inputs_check_the_standard_archive_and_its_members() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let app = expected_object(dir);
        let archive = |names: &[&str]| {
            let mut bytes = b"!<arch>\n".to_vec();
            for name in names {
                let member = link_object(name);
                let header = format!(
                    "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
                    "unit.o/",
                    0,
                    0,
                    0,
                    644,
                    member.len()
                );
                bytes.extend(header.as_bytes());
                bytes.extend(member);
                if !bytes.len().is_multiple_of(2) {
                    bytes.push(b'\n');
                }
            }
            let path = dir.join(format!("libblood_std-{}.a", hash::hex_of(&bytes)));
            fs::write(&path, bytes).unwrap();
            path.to_str().unwrap().to_owned()
        };
        let std = archive(&["blood$std.io$id", "blood$cli.cmd$id"]);
        let mixed = archive(&["blood$std.io$id", "blood$other.main$id"]);
        let unrelated = archive(&["main"]);
        for sdk in [true, false] {
            let rsp = format!("'{app}' '{std}'");
            assert_eq!(link_job(dir, sdk, &rsp, &[]).unwrap(), 0);
            let receipt = fs::read_to_string(dir.join("linked")).unwrap();
            assert!(receipt.contains("verified 1 application object"));
            assert!(link_job(dir, sdk, &format!("'{std}'"), &[]).is_err());
            for bad in [&mixed, &unrelated] {
                assert!(link_job(dir, sdk, &format!("'{app}' '{bad}'"), &[]).is_err());
            }
        }
        fs::copy(archive(&["blood$std.other$id"]), &std).unwrap();
        assert!(link_job(dir, false, &format!("'{app}' '{std}'"), &[]).is_err());
    }

    #[test]
    fn a_sysroot_before_the_response_still_requires_verified_objects() {
        let scratch = PrivateDir::new("blood-link").unwrap();
        let dir = scratch.path();
        let mut c = config();
        c.clang = dir.join("no-compiler");
        fs::write(dir.join("config.json"), serde_json::to_vec(&c).unwrap()).unwrap();
        let file = dir.join("objects.rsp");
        let rsp = format!("@{}", file.display());
        let check = |prefix: &[&str], suffix: &[&str]| {
            let mut args: Vec<_> = prefix.iter().map(|s| s.to_string()).collect();
            args.extend([rsp.clone(), "-o".into(), "app".into()]);
            args.extend(suffix.iter().map(|s| s.to_string()));
            job(dir, &args, false).unwrap_err().to_string()
        };
        fs::write(&file, "").unwrap();
        for prefix in [
            &["-isysroot/Mac OS.sdk"][..],
            &["-isysroot", "/sdk"],
            &["--sysroot=/sdk"],
            &["--sysroot", "/sdk"],
            &["-isysroot", "/sdk.o"],
            &[],
        ] {
            assert!(check(prefix, &[]).contains("did not consume"));
            assert!(check(prefix, &["extra.bc"]).contains("unsupported Blood link input"));
        }
        let object = dir.join("other app.o");
        fs::write(&object, link_object("blood$pkg.main$id")).unwrap();
        fs::write(&file, format!("'{}'", object.display())).unwrap();
        assert!(check(&["-isysroot/sdk"], &[]).contains("unverified Blood application object"));
        fs::write(&file, "@nested.rsp").unwrap();
        assert!(check(&["-isysroot/sdk"], &[]).contains("unsupported Blood link input"));
        for prefix in [
            &["-isysroot"][..],
            &["--sysroot", "-g"],
            &["-isysroot/sdk", "--sysroot=/other"],
            &["other.o"],
            &["-Xlinker", "other.o"],
        ] {
            assert!(check(prefix, &[]).contains("unrecognized Blood link"));
        }
        fs::write(&file, "-isysroot /another").unwrap();
        assert!(check(&["-isysroot/sdk"], &[]).contains("unrecognized Blood link"));
        fs::write(&file, "").unwrap();
        for suffix in [
            &["-o", "other"][..],
            &["--sysroot=/other"],
            &["-Wl,@nested.rsp"],
        ] {
            assert!(check(&["-isysroot/sdk"], suffix).contains("unrecognized Blood link"));
        }
        assert!(!dir.join("linked").exists());
    }

    #[test]
    fn object_identity_separates_compilers_settings_and_ir() {
        let mut c = config();
        let key = c.key(&["-O2".into()], "ir");
        assert_ne!(key, c.key(&["-O3".into()], "ir"));
        assert_ne!(key, c.key(&["-O2".into()], "edited"));
        c.forge = false;
        assert_ne!(key, c.key(&["-O2".into()], "ir"));
        c.forge = true;
        c.embed = false;
        assert_ne!(key, c.key(&["-O2".into()], "ir"));
        c.embed = true;
        c.pic_tls = true;
        assert_ne!(key, c.key(&["-O2".into()], "ir"));
        c.pic_tls = false;
        c.identity = Some("b".into());
        assert_ne!(key, c.key(&["-O2".into()], "ir"));
    }
}
