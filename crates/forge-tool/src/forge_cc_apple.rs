//! A standalone Apple driver can answer the version, target and header probes
//! while it preprocesses a cache miss. Keep this namespace local to the exact
//! installation and working directory. Wrappers and build-script aliases use
//! the generic compiler discovery path.
use super::{Job, Lang, Miss, Settings, explain, flags, link_plan, parse_version, target_of};
use crate::hash::Hasher;
use crate::native_cache;
use crate::native_objects::{self as native, CompilerInfo, Key, KeyEnv, Probes};
use crate::store::Store;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "forge_cc_apple_deferred.rs"]
mod deferred;
#[path = "forge_cc_apple_lookup.rs"]
mod lookup;
#[path = "forge_cc_apple_make.rs"]
mod make;
#[path = "forge_cc_apple_objc.rs"]
mod objc;
#[path = "forge_cc_apple_plan.rs"]
mod plan;
#[path = "forge_cc_apple_scans.rs"]
mod scans;

struct Installation {
    bin: PathBuf,
    settings: PathBuf,
    identity: String,
}

fn no_configs(dir: &Path) -> Option<()> {
    match fs::read_dir(dir) {
        Ok(files) => {
            for file in files {
                if file.ok()?.path().extension() == Some(OsStr::new("cfg")) {
                    return None;
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return None,
    }
    Some(())
}

fn installation(compiler: &Path) -> Option<Installation> {
    let mut h = Hasher::derive_key("forge cc local Apple installation v1");
    link_plan::environment(&mut h)?;
    let bin = link_plan::installation(compiler, &mut h)?;
    // Reject config files, even when their arguments do not appear in -v.
    no_configs(&PathBuf::from(env::var_os("HOME")?).join(".config/clang"))?;
    no_configs(Path::new("/etc/clang"))?;
    // A stock Xcode ships Swift cross-target configuration files. Track
    // installers replacing any of them and reject an active configuration
    // when reading the driver's own answer below.
    for entry in fs::read_dir(&bin).ok()? {
        let path = entry.ok()?.path();
        if path.extension() == Some(OsStr::new("cfg")) {
            link_plan::stamp(&path, &mut h)?;
        }
    }
    let sdk = match env::var_os("SDKROOT").map(PathBuf::from) {
        Some(root) if root.is_absolute() => root,
        Some(_) => return None,
        None => link_plan::default_sdk(&bin)?,
    };
    native_cache::xcode_sdk_identity(&sdk, &mut h)?;
    // Changes to the selected driver or its installation invalidate even
    // direct hits. The preprocessor checks the resolved directory on misses.
    for path in [
        bin.parent()?.join("lib/clang"),
        bin.parent()?.join("lib"),
        sdk.clone(),
    ] {
        link_plan::stamp(&path, &mut h)?;
    }
    Some(Installation {
        bin,
        settings: sdk.join("SDKSettings.json"),
        identity: h.hex(),
    })
}

fn probe(stderr: &[u8], bin: &Path, options: &[String]) -> Option<()> {
    let text = std::str::from_utf8(stderr).ok()?;
    let mut lines = text.lines();
    lines.next()?.strip_prefix("Apple clang version ")?;
    let version = parse_version(text)?;
    if version.clang? < super::OLDEST_CLANG || !target_of(options, &version.target).ok()?.macho() {
        return None;
    }
    let installed = lines.find_map(|line| line.strip_prefix("InstalledDir: "))?;
    if Path::new(installed) != bin {
        return None;
    }
    // The echoed cc1 command itself contains -Wdate-time. Only the
    // diagnostic lines can tell us whether a clock macro was expanded.
    let mut commands = 0;
    for line in text.lines() {
        if line.starts_with(" \"") && line.contains("\" -cc1 ") {
            commands += 1;
        } else if line.starts_with("Configuration file:")
            || native::stderr_has_date_time_warning(line.as_bytes())
        {
            return None;
        }
    }
    (commands == 1).then_some(())
}

/// The explicit -I arguments precede the system directories. Only peel
/// them off when Clang reports every one in order, spelled exactly as on
/// the command line. In other cases use the separate system-only query.
fn system_paths(options: &[String], stderr: &[u8]) -> Option<native::SystemSearchDirs> {
    if native::DIRECT_INCLUDE_ENV
        .iter()
        .any(|name| env::var_os(name).is_some())
        || stderr.split(|b| *b == b'\n').any(|line| {
            line.trim_ascii_start()
                .starts_with(b"ignoring duplicate directory")
        })
    {
        return None;
    }
    let mut paths = native::parse_system_search_dirs(stderr)?;
    let mut count = 0;
    for (arg, value) in flags(options) {
        if let Some(joined) = arg.strip_prefix("-I") {
            let name = if joined.is_empty() { value? } else { joined };
            let native::SearchEntry::Dir(dir) = paths.entries.get(count)? else {
                return None;
            };
            if matches!(name, "" | "-") || dir.as_os_str() != name {
                return None;
            }
            count += 1;
        } else if [
            "-F",
            "-iquote",
            "-isystem",
            "-idirafter",
            "-iframework",
            "-iprefix",
            "-iwithprefix",
        ]
        .iter()
        .any(|prefix| arg.starts_with(prefix))
        {
            return None;
        }
    }
    paths.entries.drain(..count);
    Some(paths)
}

fn preprocess(
    job: &Job,
    c: &native::Compile,
    bin: &Path,
    info: &CompilerInfo,
    env: &KeyEnv<'_>,
    plan: Option<&plan::Plan>,
) -> Option<Key> {
    let mut cmd = Command::new(&job.clang);
    cmd.args(native::preprocess_command_args(c, true))
        .arg("-v")
        .stdin(Stdio::null());
    let out = crate::child::output(&mut cmd).ok()?;
    if !out.status.success() {
        return None;
    }
    probe(&out.stderr, bin, &c.options)?;
    if let Some(paths) = system_paths(&c.options, &out.stderr) {
        let _ = info.system_dirs.set(Some(paths));
    }
    if let Some(plan) = plan {
        plan.observe(&out.stderr);
    }
    native::key_inner(c, &out.stdout, env, true)
}

/// A Make job already holding the last available token cannot run the
/// preprocessor beside the frontend. On a first build obtain the dependency
/// list and the IR in one invocation. This stays an optional fast path.
/// Unrecognized output (including any diagnostic) is never replayed.
fn make_job() -> bool {
    ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].iter().any(|k| {
        env::var(k).ok().is_some_and(|s| {
            s.split_whitespace()
                .any(|v| v.starts_with("--jobserver-auth=") || v.starts_with("--jobserver-fds="))
        })
    })
}

fn only_probe_output(text: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(text) else {
        return false;
    };
    let mut list = false;
    for line in s.lines() {
        if line == "#include <...> search starts here:" {
            list = true;
        } else if line == "End of search list." {
            if !list {
                return false;
            }
            list = false;
        } else if !(list && line.starts_with(' ')
            || line.starts_with("Apple clang version ")
            || line.starts_with("clang -cc1 version ")
            || line.starts_with("Target: ")
            || line.starts_with("Thread model: ")
            || line.starts_with("InstalledDir: ")
            || line.starts_with("ignoring nonexistent directory \"")
            || line.starts_with("ignoring duplicate directory \"")
            || line == " (in-process)"
            || line.starts_with(" \"") && line.contains("\" -cc1 ")
            || line == "#include \"...\" search starts here:")
        {
            return false;
        }
    }
    !list && s.ends_with("End of search list.\n")
}

fn frontend(
    early: &super::Ahead<'_>,
    bin: &Path,
    info: &CompilerInfo,
    store: &Store,
    settings: &Path,
    system_deps: bool,
) -> Option<super::Emitted> {
    let start = std::time::Instant::now();
    let c = early.c;
    let args: Vec<&String> = c.options.iter().chain([&c.source]).collect();
    let mut cmd = early.job.ir_command(&[], &args, Path::new("-"));
    cmd.args([
        "-fintegrated-cc1",
        "-Wdate-time",
        if system_deps { "-MD" } else { "-MMD" },
        "-MT",
        super::DEPS_TARGET,
        "-MF",
    ])
    .arg(&early.deps);
    let out = make::run(early, store, info, bin, settings, cmd)?;
    if let Some(paths) = system_paths(&c.options, &out.stderr) {
        let _ = info.system_dirs.set(Some(paths));
    }
    Some(super::Emitted {
        ir: out.stdout,
        stderr: Vec::new(),
        status: out.status,
        took: start.elapsed(),
    })
}

/// A direct-only object lives under its own domain. The driver, options,
/// working directory and source are in the direct key. The emitted module
/// pins all the code, including preprocessing choices. A full header walk
/// must succeed before the object is reachable by its direct manifest.
fn frontend_key(
    early: &super::Ahead<'_>,
    ir: &super::Emitted,
    dk: &native::DirectKeys,
    settings: &Path,
    store: &Store,
    defer: impl FnOnce(&Key, &[PathBuf]) -> bool,
) -> Option<(Key, Option<PathBuf>)> {
    let mut files = std::collections::BTreeSet::new();
    let mut inputs = super::listed_files(&fs::read(&early.deps).ok()?)?;
    if inputs.first().is_some_and(|p| p == settings) {
        inputs.remove(0);
    }
    for path in &inputs {
        let file = early.cwd.join(path);
        // Apple Clang inserts the SDK settings independently of includes.
        // The installation identity already tracks this exact file.
        if file != settings {
            files.insert(file);
        }
    }
    if !files.contains(&early.cwd.join(&early.c.source))
        || files.len() > native::MAX_DIRECT_INCLUDED
    {
        return None;
    }
    let mut h = Hasher::derive_key("forge cc Apple frontend dependency object v1");
    h.field(&dk.exact);
    h.field(&ir.ir);
    let exact = h.hex();
    let mut key = Key {
        exact_only: false,
        direct_exact_only: false,
        shared: exact.clone(),
        exact,
        files,
        file_records: Vec::new(),
        preprocess_sha: String::new(),
        moved: Default::default(),
        pch: Vec::new(),
    };
    let busy_search_root = early.job.level == 0
        && changing_include_root(&early.c.options, &key.files, early.cwd, early.started);
    if !busy_search_root && !defer(&key, &inputs) {
        read_records(
            early.job,
            store,
            &mut key,
            early.cwd,
            settings,
            early.started,
        )?;
    }
    let absent = lookup::missing(early.cwd, early.c, &key, &inputs);
    Some((key, absent))
}

// When Make writes a sibling object under -I., looking for absent
// SDK header overrides will reach a directory newer than the frontend.
// Avoid scanning those headers for a manifest we cannot publish. As
// with an opaque include, only a new, identical IR can hit.
fn changing_include_root(
    options: &[String],
    files: &std::collections::BTreeSet<PathBuf>,
    cwd: &Path,
    started: std::time::SystemTime,
) -> bool {
    options
        .iter()
        .any(|arg| matches!(arg.as_str(), "-I." | "-I./"))
        && files.iter().any(|path| !path.starts_with(cwd))
        && !super::is_settled(cwd, started)
}

fn read_records(
    job: &Job,
    store: &Store,
    key: &mut Key,
    cwd: &Path,
    settings: &Path,
    started: std::time::SystemTime,
) -> Option<()> {
    let mut file_records = Vec::with_capacity(key.files.len());
    let table = (key.files.len() >= 32).then(|| job.salted("forge cc Apple header scans v2"));
    let mut memo = table.as_ref().map(|key| scans::Memo::load(store, key));
    // Discover opaque project headers before scanning the entire SDK.
    let project = key.files.iter().filter(|p| p.starts_with(cwd));
    let external = key.files.iter().filter(|p| !p.starts_with(cwd));
    for path in project.chain(external) {
        let record = if let Some(cache) = &mut memo {
            cache.read(path, settings.parent()?, started)
        } else {
            let (mut record, data) = native::read_file_record(path, None)?;
            record.scan = native::scan_headers(&data, true);
            record.scan.is_some().then_some(record)
        };
        let Some(record) = record else {
            // An opaque include rules out direct mode at every level.
            // Reuse only an exact match of a newly emitted module. Keep
            // every dependency for the final file checks, but never
            // publish even a partial set of scans as a manifest.
            file_records.clear();
            break;
        };
        if record.id? != super::settled_input(path, started)? {
            return None;
        }
        file_records.push(record);
    }
    if let (Some(key), Some(memo)) = (&table, &memo) {
        memo.save(store, key);
    }
    key.file_records = file_records;
    Some(())
}

fn prefer_preprocessing(dk: &native::DirectKeys) -> String {
    let mut h = Hasher::derive_key("forge cc Apple preprocessing hint v1");
    h.field(&dk.exact);
    h.hex()
}

/// Returns None for an unrecognized installation, an ineligible command or
/// a failed preflight. The ordinary driver still has the original argv.
pub(super) fn run(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Option<u8> {
    if !super::standalone_driver(compiler) {
        return None;
    }
    let settings = Settings::decode(&env::var(super::MODE).ok()?);
    let root = PathBuf::from(env::var_os(native::STORE).filter(|s| !s.is_empty())?);
    compile(compiler, driver, args, &settings, &root, false)
}

/// The caller has already selected the compiler, cache root and language
/// modes. Keep these local, without mutating the process environment.
pub(super) fn in_process(launch: &super::driver::Launch<'_>, args: &[String]) -> Option<i32> {
    let (settings, root) = launch.batch?;
    if [super::MODE, super::FRONTEND, super::EXPLAIN, native::STORE]
        .iter()
        .any(|name| env::var_os(name).is_some())
    {
        return None;
    }
    let compiler = launch.compiler;
    let args: Vec<OsString> = args.iter().map(Into::into).collect();
    let driver = compiler.file_name()?;
    let explain = &super::CLI_EXPLAIN;
    explain.store(launch.explaining(), std::sync::atomic::Ordering::Relaxed);
    let status = compile(compiler, driver, &args, settings, root, true);
    explain.store(false, std::sync::atomic::Ordering::Relaxed);
    status.map(i32::from)
}

fn compile(
    compiler: &Path,
    driver: &OsStr,
    args: &[OsString],
    settings: &Settings,
    root: &Path,
    in_process: bool,
) -> Option<u8> {
    let driver_str = driver.to_str()?;
    if ["__FORGE_SESSION", "OUT_DIR", super::LTO, super::SKIP]
        .iter()
        .any(|name| env::var_os(name).is_some())
    {
        return None;
    }
    let c = native::parse(args)?;
    let language = native::infer_language(&c, driver_str)?;
    let lang = Lang::of(language)?;
    let objc = matches!(language, "objective-c" | "objective-c++");
    if objc && (!in_process || c.dep.is_some() || super::other_objc_runtime(&c.options).is_some())
        || c.debug
        || !c.pch.is_empty()
        || c.plain_asm
        || settings.of(lang).mode != super::Mode::Forge
        // An explicitly selected, identical driver gets the same probes.
        // Do not resolve aliases: argv[0] can change Clang's behaviour.
        || settings.of(lang).clang.as_deref().is_some_and(|p| p.as_os_str() != compiler.as_os_str())
        || super::standalone_level(&c, compiler, true).is_none()
        || c.options
            .iter()
            .any(|arg| native::names_the_clock(arg.as_bytes()) || arg.starts_with("-flto"))
    {
        return None;
    }
    let cwd = env::current_dir().ok()?;
    let output = cwd.join(&c.output);
    if !output.parent()?.is_dir() || fs::symlink_metadata(&output).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    let Installation {
        bin,
        identity,
        settings: sdk_settings,
    } = installation(compiler)?;
    let job = Job::prepare(compiler, driver, args, settings, true)?;
    let started = job.started;
    let info = CompilerInfo::new(identity, Probes::BOTH);
    // A new home has no direct manifests. Hash the running image in
    // parallel with preprocessing and IR generation, still requiring the
    // full content digest before either cache lookup or publication.
    let single = c.dep.is_none() && make_job();
    let version = root.join(crate::store::STORE_VERSION);
    let cold = !single && !version.exists();
    let store = Store::new(root).without_exdev_note();
    let env = KeyEnv {
        driver: driver_str,
        identity: &info.identity,
        prefixes: &[],
        remaps: &[],
        cwd: &cwd,
        forge: true,
    };
    let mut raw = native::compute_direct_keys(&c, &info.identity, driver_str, &[], &[], &cwd);
    if objc {
        let temp = version.join("frontend");
        crate::store::create_private_dir_all(&temp).ok()?;
        let ahead = job.ahead(&c, &[], &temp.join("deps"), &cwd, started)?;
        let env = objc::Environment {
            store: &store,
            bin: &bin,
            settings: &sdk_settings,
            info: &info,
            driver: driver_str,
        };
        return objc::compile(&ahead, &env, raw?, &output)
            .map(|result| result.unwrap_or_else(|()| exec_compiler(compiler, args)));
    }
    let first_make = single && raw.is_some() && !version.join("direct").is_dir();
    let mut direct = if cold || first_make {
        None
    } else {
        job.identify()?;
        job.direct_keys(raw.take(), &store, &c, None, &cwd)?
    };
    let hit = |stderr: &[u8]| {
        native::log("cc-hit", &c.source, started, "direct");
        let _ = std::io::stderr().write_all(stderr);
        Some(0)
    };
    if let Some(keys) = &direct
        && let Some(stderr) = native::try_direct_hit(&store, keys, &c, &output, None, &cwd, started)
    {
        return hit(&stderr);
    }

    if let Some(result) = job.precompiled(&store, root, &c, &info, driver_str, &cwd) {
        return Some(result.unwrap_or_else(|_| exec_compiler(compiler, args)));
    }

    let scan = deferred::Context {
        job: &job,
        store: &store,
        cwd: &cwd,
        compiler,
        driver: driver_str,
        info: &info,
        c: &c,
        settings: &sdk_settings,
    };
    let mut may_defer = single && scan.eligible();
    if may_defer
        && let Some(dk) = direct.as_ref()
        && let Some(text) = scan.pending(dk)
    {
        if let Some(stderr) = scan.validate(dk, &text, &output) {
            explain(&format!("{}: validated deferred scan", c.source));
            return hit(&stderr);
        }
        may_defer = false;
    }
    let mut pending = None;
    // Keep internal dependency files out of the header search. In
    // particular, writing them next to the object invalidates -I. builds.
    let workspace = version.join("frontend");
    let temp = if crate::store::create_private_dir_all(&workspace).is_ok() {
        workspace.join("deps")
    } else {
        output.clone()
    };
    let search_dirs = native::SearchDirSnapshot::capture(&c, &cwd);
    let ahead = job.ahead(&c, &[], &temp, &cwd, started);
    let plan = if in_process && !single && ahead.is_some() {
        plan::Plan::new(compiler, &bin, &sdk_settings, &c)
    } else {
        None
    };
    // Without a direct directory neither a manifest nor a scheduling
    // hint can hit. Let the caller hash Forge while its one child runs.
    let mut hint = direct.as_ref().filter(|_| single).map(prefer_preprocessing);
    let first = if first_make
        || hint
            .as_ref()
            .is_some_and(|h| store.read_direct(h, 16).is_none())
    {
        ahead
            .as_ref()
            .and_then(|early| frontend(early, &bin, &info, &store, &sdk_settings, true))
    } else {
        None
    };
    if first_make {
        // Also required when there was no suitable frontend command.
        job.identify()?;
        direct = job.direct_keys(raw.take(), &store, &c, None, &cwd)?;
        hint = direct.as_ref().map(prefer_preprocessing);
    }
    let lookup = || {
        if let (Some(ir), Some(early), Some(dk)) = (&first, &ahead, &direct) {
            if let Some((key, first_absent)) =
                frontend_key(early, ir, dk, &sdk_settings, &store, |key, inputs| {
                    if may_defer {
                        pending = scan.capture(dk, key, inputs);
                    }
                    pending.is_some()
                })
            {
                if key.file_records.is_empty() {
                    // A header list alone cannot serve a hit. This lookup
                    // checks the complete module just emitted by Clang.
                    return Some(
                        match native::restore(&store, &key.exact, false, &output, None, || native::inputs_unchanged(compiler, &[], &c, &key, started)) {
                            Some(stderr) => Err(stderr),
                            None => Ok((key, None, None)),
                        },
                    );
                }
                // A concurrent compilation may change a search directory.
                // That rules out a direct hit. The exact IR is still a valid
                // object key, checked again by the frontend on the next run.
                let draft = native::prepare_direct_after_lookup(
                    compiler,
                    &info,
                    driver_str,
                    &[],
                    &c,
                    &early.deps,
                    &key,
                    dk,
                    &key.shared,
                    true,
                    &[],
                    &cwd,
                    started,
                    first_absent.as_deref(),
                );
                if let Some(stderr) = native::restore(&store, &key.shared, false, &output, None, || native::inputs_unchanged(compiler, &[], &c, &key, started)) {
                    if let Some(draft) = draft
                        && native::inputs_unchanged(compiler, &[], &c, &key, started)
                    {
                        let _ = native::publish_direct(&store, draft);
                    }
                    return Some(Err(stderr));
                }
                return Some(Ok((key, None, draft)));
            }
            // A second include walk cannot help with opaque headers.
            direct = None;
            // Only a scheduling hint. A hit always requires the verified
            // direct manifest or the full preprocessed object key.
            if let Some(h) = &hint
                && let Ok(Some(_lock)) = store.write_lock()
            {
                let _ = store.write_direct(h, "preprocess");
            }
        }
        let read = || preprocess(&job, &c, &bin, &info, &env, plan.as_ref());
        let mut key = if cold {
            let (read, ready) = forge::ir::threads::join(read, || job.identify());
            ready?;
            read?
        } else {
            read()?
        };
        job.salt_key(&mut key);
        for k in [&key.shared, &key.exact] {
            if let Some(stderr) = native::restore(&store, k, false, &output, None, || native::inputs_unchanged(compiler, &[], &c, &key, started)) {
                if let Some(ahead) = &ahead {
                    ahead.cancel();
                }
                return Some(Err(stderr));
            }
        }
        let mut draft = None;
        if cold {
            direct = job.direct_keys(raw, &store, &c, None, &cwd)?;
        }
        if let Some(ahead) = &ahead {
            if !ahead.is_wanted(&store, &key) {
                ahead.cancel();
            } else if let Some(dk) = direct.take() {
                // Check the include search while Clang still writes the IR.
                // The final object often shares a directory with headers.
                // Preparing now avoids changing that directory ourselves
                // before looking for newly shadowed includes. Publish only
                // after the normal input and object checks in Job::save.
                draft = native::prepare_direct(
                    compiler,
                    &info,
                    driver_str,
                    &[],
                    &c,
                    &output,
                    &key,
                    &dk,
                    &key.shared,
                    true,
                    &[],
                    &cwd,
                    started,
                );
            }
        }
        Some(Ok((key, direct, draft)))
    };
    let (found, ir) = if first.is_some() {
        (lookup(), first)
    } else {
        match &ahead {
            Some(early) => forge::ir::threads::join(lookup, || {
                early.run_frontend(true, |cmd| match &plan {
                    Some(plan) => plan.frontend(&cmd),
                    None => cmd,
                })
            }),
            None => (lookup(), None),
        }
    };
    let (key, direct, draft) = match found? {
        Ok(found) => found,
        Err(stderr) => {
            if let Some(note) = pending {
                note.save(&store, &c.source);
            }
            return hit(&stderr);
        }
    };
    let ir = ir.and_then(|mut ir| {
        let early = ahead.as_ref()?;
        if let Some(plan) = &plan {
            if !ir.status.success() {
                return None;
            }
            plan.verified(&ir.stderr, &early.deps, job.level, &c)?;
            ir.stderr.clear();
        }
        early.read_the_files_of(&key, &ir).then_some(ir)
    });
    drop(ahead);
    // A module key must never be published with a fresh compilation
    // of files that could have changed since that module was hashed.
    if key.preprocess_sha.is_empty() && ir.is_none() {
        return None;
    }
    let source = if plan.is_some() && ir.is_some() {
        "verified frontend command"
    } else if key.preprocess_sha.is_empty() && key.file_records.is_empty() {
        "exact frontend IR"
    } else if key.preprocess_sha.is_empty() {
        "dependencies from the frontend"
    } else {
        "probes from preprocessing"
    };
    let via = if in_process { "in process, " } else { "" };
    explain(&format!("{}: Apple Clang {via}{source}", c.source));
    let miss = Miss {
        store: &store,
        c: &c,
        key: &key,
        direct: direct.as_ref(),
        info: &info,
        driver: driver_str,
        remap_flags: &[],
        prefixes: &[],
        output: &output,
        search_dirs,
    };
    // On timeout the exec below disposes of the worker thread. Restarting
    // the standalone command would re-enter its normal compiler selection.
    if let Some(status) = job.miss_with_draft(&miss, ir, draft, forge::ir::threads::surrender) {
        if status == 0
            && let Some(note) = pending
        {
            note.save(&store, &c.source);
        }
        return Some(status);
    }
    Some(exec_compiler(compiler, args))
}

// Do not retry an unsupported lowering via the slow discovery path.
fn exec_compiler(compiler: &Path, args: &[OsString]) -> u8 {
    use std::os::unix::process::CommandExt as _;
    let error = Command::new(compiler).args(args).exec();
    eprintln!("forge: cannot run {}: {error}", compiler.display());
    127
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_for_external_headers_under_a_changed_build_directory() {
        use std::time::{Duration, SystemTime};
        let cwd = std::env::current_dir().unwrap();
        let local = [cwd.join("a.cc"), cwd.join("a.h")];
        let files = [cwd.join("a.cc"), cwd.parent().unwrap().join("api.h")].into();
        let before = SystemTime::UNIX_EPOCH;
        let after = SystemTime::now() + Duration::from_secs(60);
        let options = ["-O0".into(), "-I.".into()];
        assert!(changing_include_root(&options, &files, &cwd, before));
        assert!(!changing_include_root(&options, &files, &cwd, after));
        assert!(!changing_include_root(
            &options,
            &local.into(),
            &cwd,
            before
        ));
        assert!(!changing_include_root(
            &["-Iinc".into()],
            &files,
            &cwd,
            before
        ));
    }

    #[test]
    fn verbose_paths_can_separate_explicit_user_directories() {
        let options = ["-DIN=1", "-I.", "-I", "my include", "-std=c++17"].map(String::from);
        let text = concat!(
            "ignoring nonexistent directory \"/opt/stale\"\n",
            "#include <...> search starts here:\n .\n my include\n /sdk/inc\n",
            " /sdk/lib (framework directory)\nEnd of search list.\n"
        );
        let actual = system_paths(&options, text.as_bytes()).unwrap();
        assert_eq!(
            actual.entries,
            [
                native::SearchEntry::Dir("/sdk/inc".into()),
                native::SearchEntry::Framework("/sdk/lib".into()),
            ]
        );
        assert_eq!(actual.missing, [PathBuf::from("/opt/stale")]);
        for invalid in [
            text.replace(" my include\n", ""),
            text.replace(" my include\n", " my include (framework directory)\n"),
            text.replace(" .\n", " /other\n"),
            text.replace(" .\n my include", " my include\n ."),
            format!("ignoring duplicate directory \".\"\n{text}"),
        ] {
            assert!(
                system_paths(&options, invalid.as_bytes()).is_none(),
                "{invalid}"
            );
        }
        for arg in ["-isystem", "-iquote", "-F", "-idirafter", "-I-"] {
            let mut other = options.to_vec();
            other.push(arg.to_string());
            assert!(system_paths(&other, text.as_bytes()).is_none());
        }
    }

    #[test]
    fn verbose_frontend_output_must_be_only_the_expected_probe() {
        let v = concat!(
            "Apple clang version 21.0.0\nTarget: arm64-apple-darwin27.1.0\n",
            "InstalledDir: /bin\n (in-process)\n \"/bin/clang\" -cc1 -Wdate-time\n",
            "clang -cc1 version 21.0.0 default target arm64-apple-darwin27.1.0\n",
            "#include \"...\" search starts here:\n#include <...> search starts here:\n",
            " /usr/include\nEnd of search list.\n",
        );
        assert!(only_probe_output(v.as_bytes()));
        for invalid in [
            v.replace("clang -cc1 version", "src.cc:2: warning: message"),
            v.replace("Target:", "Configuration file:"),
            v.replace("#include <...> search starts here:", "End of search list."),
            format!("{v}src.cc: note: unused variable\n"),
            format!("{v}1 warning generated.\n"),
        ] {
            assert!(!only_probe_output(invalid.as_bytes()), "{invalid}");
        }
    }

    #[test]
    fn only_a_matching_verbose_clang_without_clock_warnings_qualifies() {
        let text = "Apple clang version 21.0.0\nTarget: arm64-apple-darwin27.1.0\nInstalledDir: /bin\n \"/bin/clang\" -cc1 -Wdate-time\n";
        let accepts = |s: &str| probe(s.as_bytes(), Path::new("/bin"), &[]).is_some();
        assert!(accepts(text));
        for change in [
            text.replace("/bin", "/other"),
            text.replace("21.0", "13.0"),
            text.replace("Apple clang", "clang"),
            format!("{text}x.h:4:2: warning: macro expands to the time [-Wdate-time]\n"),
            format!("{text}Configuration file: /untracked\n"),
            text.repeat(2),
        ] {
            assert!(!accepts(&change));
        }
    }
}
