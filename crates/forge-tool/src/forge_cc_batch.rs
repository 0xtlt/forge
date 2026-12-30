//! One cc1 per stripe of independent misses. Only accept complete, silent
//! output. The original alias handles any unclaimed unit, including warnings.
//! The fast key is deliberately local: all source bytes, the resolved command
//! and either the validated prefix closure or a freshly emitted module.
//! No synthetic PCH is ever named
//! in a user's arguments, object manifests or dependency files.

use super::{Launch, Unit, ended};
use crate::native_objects::{self as native, forge_cc as cc};
use crate::{
    hash::Hasher,
    store::{FileIdentity, Store},
};
use cc::{Lang, Mode, Work};
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::time::{Instant, SystemTime};

#[path = "forge_cc_pch.rs"]
mod pch;

struct Input {
    index: usize,
    compile: native::Compile,
    id: FileIdentity,
    digest: String,
    dependencies: Option<Vec<u8>>,
}

impl Input {
    fn source(&self) -> &str {
        &self.compile.source
    }

    fn unchanged(&self) -> bool {
        FileIdentity::from_path(Path::new(self.source())) == Some(self.id)
    }

    // Keep speculative writes private. An unsuccessful unit's isolated
    // retry owns both its diagnostics and the fate of its dependency file.
    fn publish_dependencies(&self) -> Option<()> {
        if let Some(dep) = &self.compile.dep {
            let path = std::env::current_dir().ok()?.join(&dep.file);
            native::write_dep_file(&path, self.dependencies.as_deref()?)?;
        }
        Some(())
    }
}

// A complete, literal prefix. A second include graph in the body needs
// ordinary preprocessing and its own search proof. The direct scanner also
// rules out splices, computed includes, probes and opaque directives.
fn prefix(source: &str) -> Option<String> {
    let scan = native::scan_direct_source(source.as_bytes(), false)?;
    if native::has_line_continuation(source.as_bytes())
        || scan.uses_file_macro
        || scan.has_line_directive
        || !scan.computed.is_empty()
        || native::reads_untracked_input(source.as_bytes(), true)
        || [
            "__BASE_FILE__",
            "__INCLUDE_LEVEL__",
            "__FILE",
            "__has_include",
            "__builtin_FILE",
            "__builtin_source_location",
            "##",
            "%:",
            "_Pragma",
            "__pragma",
            "include_next",
        ]
        .iter()
        .any(|needle| source.contains(needle))
        || source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').any(|word| matches!(word, "module" | "import"))
    {
        return None;
    }
    let mut prefix = String::new();
    let mut found = scan.directives.iter();
    for line in source.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(name) = line.strip_prefix("#include <").and_then(|s| s.strip_suffix('>')) else { break };
        let directive = found.next()?;
        if directive.next || directive.kind != native::IncludeKind::Angle || directive.name != name || !pch::standard_header(name) {
            return None;
        }
        prefix.push_str(line);
        prefix.push('\n');
    }
    found.next().is_none().then_some(prefix)
}

fn safe_options(options: &[String]) -> bool {
    cc::flags(options).all(|(flag, value)| match flag {
        "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Oz" | "-fPIC" | "-fpic" | "-fno-exceptions" | "-fno-rtti" | "-pthread"
        | "-stdlib=libc++" | "-I" | "-arch" | "-target" => true,
        "-D" | "-U" => value.is_some_and(simple_macro),
        _ if flag.starts_with("-D") || flag.starts_with("-U") => simple_macro(&flag[2..]),
        _ => ["-I", "-std=", "--target=", "-mmacosx-version-min="].iter().any(|prefix| flag.starts_with(prefix)),
    })
}

fn simple_macro(s: &str) -> bool {
    !s.starts_with('_')
        && s.split_once('=').is_none_or(|(_, v)| v.bytes().all(|b| b.is_ascii_digit()))
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'='))
}

// Copy the program and the command-local environment (in particular
// Hub's deployment target), without any input or output arguments.
fn compiler(driver: &Command) -> Command {
    let mut cmd = Command::new(driver.get_program());
    for (name, value) in driver.get_envs() {
        if let Some(value) = value {
            cmd.env(name, value);
        } else {
            cmd.env_remove(name);
        }
    }
    cmd
}

// Remove only the two per-input fields. Retain '-o -': letting cc1 infer
// filenames would overwrite a user's .ll files next to their sources.
fn resolve(driver: &Command, options: &[String], inputs: &[&str]) -> Option<Vec<String>> {
    let out = compiler(driver)
        .arg("-###")
        .args(options)
        .args(["-S", "-emit-llvm", "-Xclang", "-disable-llvm-passes"])
        .args(inputs)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() || !out.stdout.is_empty() {
        return None;
    }
    let plan = std::str::from_utf8(&out.stderr).ok()?;
    let own = cc::parse_version(plan)?;
    if plan.lines().any(|line| line.starts_with("Configuration file: "))
        || own.clang? < cc::OLDEST_CLANG
        || cc::is_zig(Path::new(driver.get_program()))
    {
        return None;
    }
    cc::target_of(options, &own.target).ok()?;
    let commands = super::frontends(plan)?;
    if commands.len() != inputs.len() {
        return None;
    }
    let mut common = None;
    for (mut argv, &input) in commands.into_iter().zip(inputs) {
        let name = Path::new(input).file_name()?.to_str()?;
        if argv.pop()?.as_str() != input {
            return None;
        }
        for (flag, expected) in [("-main-file-name", name.to_string()), ("-o", format!("{}.ll", super::stem(name)))] {
            let at = argv.iter().position(|a| a == flag)?;
            if argv.get(at + 1)? != &expected {
                return None;
            }
            argv.drain(at..at + 2);
            if argv.iter().any(|a| a == flag) {
                return None;
            }
        }
        if common.as_ref().is_some_and(|c| c != &argv) {
            return None;
        }
        common = Some(argv);
    }
    let argv = common?;
    if argv.iter().any(|a| {
        a.starts_with("-include")
            || a.starts_with("-fmodule")
            || a.starts_with("-ivfsoverlay")
            || matches!(a.as_str(), "-load" | "-plugin" | "-dependency-file" | "-serialize-diagnostic-file" | "-imacros")
    }) {
        return None;
    }
    Some(argv)
}

// The index locates a candidate. The content fingerprints of the driver,
// frontend and libraries are part of the proof on both writes and reads.
fn command_key(driver: &Command, options: &[String], argv: &[String], prefix: &str) -> Option<String> {
    let mut h = Hasher::derive_key("forge cc resolved prefix v1");
    h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    h.field(driver.get_program().as_encoded_bytes());
    for path in [Path::new(driver.get_program()), Path::new(argv.first()?)] {
        h.field(native::format_file_id(&FileIdentity::from_path(path)?));
    }
    for args in [options, argv] {
        h.field(args.len().to_le_bytes());
        for arg in args {
            h.field(arg);
        }
    }
    for name in native::KEY_ENV.iter().chain(native::DIRECT_INCLUDE_ENV).chain(&[
        "PATH",
        "PWD",
        "HOME",
        "DEVELOPER_DIR",
        "SDKROOT",
        "MACOSX_DEPLOYMENT_TARGET",
        "DYLD_LIBRARY_PATH",
        "LD_LIBRARY_PATH",
    ]) {
        h.field(name);
        let value = driver.get_envs().find(|(k, _)| k == name).map_or_else(|| std::env::var_os(name), |(_, v)| v.map(OsString::from));
        h.field([u8::from(value.is_some())]);
        h.field(value.unwrap_or_default().as_encoded_bytes());
    }
    h.field(prefix);
    Some(h.hex())
}

fn fingerprint(driver: &Command, argv: &[String]) -> Option<String> {
    let mut h = Hasher::derive_key("forge cc frontend identity v1");
    h.field(crate::native_cache::compiler_identity(Path::new(driver.get_program()))?);
    let frontend = Path::new(argv.first()?);
    h.field(crate::native_cache::binary_content_hash(frontend, &mut fs::File::open(frontend).ok()?)?);
    Some(h.hex())
}

fn object_key(command: &str, salt: &str, closure: &str, input: &Input) -> String {
    let mut h = Hasher::derive_key("forge cc closed translation unit v1");
    for field in [command, salt, closure, input.source(), &input.digest] {
        h.field(field);
    }
    h.hex()
}

fn success(launch: &Launch<'_>, input: &Input, what: &str) -> Output {
    let stderr = if launch.explain { format!("{}: {}: {what}\n", launch.lang.command(), input.source()).into_bytes() } else { Vec::new() };
    Output { status: ExitStatus::from_raw(0), stdout: Vec::new(), stderr }
}

#[derive(PartialEq, Eq)]
enum Headers {
    Prefix(String),
    Independent,
}

// A project header can depend on macros, include order and the main file.
// Only share the driver's plan. Each frontend gets a new preprocessor and
// the cache lookup will use its complete, freshly emitted module.
fn headers(lang: Lang, text: &str, deps: bool) -> Option<Headers> {
    if let Some(prefix) = prefix(text) {
        return Some(Headers::Prefix(prefix));
    }
    if cfg!(target_os = "macos")
        && lang == Lang::C
        && !deps
        && native::scan_source_for_direct(text.as_bytes())?
            .directives
            .iter()
            .any(|d| d.kind == native::IncludeKind::Quote)
    {
        return Some(Headers::Independent);
    }
    None
}

// The driver has already split link and output arguments. Reject aliases
// and per-input options that would make one frontend observe another unit.
fn read_inputs(
    launch: &Launch<'_>,
    units: &[Unit],
    options: &[String],
    members: &[(usize, String)],
) -> Option<(Vec<Input>, Headers)> {
    let (settings, _) = launch.batch?;
    let lang = launch.lang;
    let cwd = std::env::current_dir().ok()?;
    let driver = launch.compiler.file_name()?.to_str()?;
    let package = std::env::var("CARGO_PKG_NAME").ok();
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    let mut stems = HashSet::new();
    let mut paths = HashSet::new();
    let mut inputs = Vec::new();
    let mut common = None;
    for (index, source) in members {
        let unit = &units[*index];
        let args: Vec<OsString> = unit.args.iter().map(Into::into).collect();
        let c = native::parse(&args)?;
        let language = native::infer_language(&c, driver)?;
        let path = cwd.join(source);
        for output in std::iter::once(&c.output).chain(c.dep.iter().map(|d| &d.file)) {
            if output == Path::new("-") || fs::symlink_metadata(output).is_ok_and(|m| !m.is_file()) {
                return None;
            }
            let dest = cwd.join(output);
            let name = dest.parent()?.canonicalize().ok()?.join(dest.file_name()?);
            if !paths.insert(name.to_str()?.to_lowercase()) {
                return None;
            }
        }
        if c.options != options
            || unit.lto.is_some()
            || !c.pch.is_empty()
            || c.debug
            || !matches!((lang, language), (Lang::C, "c") | (Lang::Cxx, "c++"))
            || !stems.insert(super::stem(source).to_lowercase())
            || source.contains(['\n', '\r', '\'', '"', '\\'])
            || cc::denied(package.as_deref(), manifest.as_deref(), &path, &settings.allow).is_some()
        {
            return None;
        }
        if !fs::symlink_metadata(&path).ok()?.is_file() || !paths.insert(path.canonicalize().ok()?.to_str()?.to_lowercase()) {
            return None;
        }
        let (record, data) = native::read_file_record(&path, None)?;
        let text = std::str::from_utf8(&data).ok()?;
        let includes = headers(lang, text, c.dep.is_some())?;
        if common.as_ref().is_some_and(|p| p != &includes) {
            return None;
        }
        common = Some(includes);
        inputs.push(Input { index: *index, compile: c, id: record.id?, digest: record.sha, dependencies: None });
    }
    Some((inputs, common?))
}

pub(super) fn compile(
    launch: &Launch<'_>,
    units: &[Unit],
    options: &[String],
    members: &[(usize, String)],
    scratch: &Path,
    done: &mut [Option<Output>],
) -> Option<()> {
    let (settings, root) = launch.batch?;
    let lang = launch.lang;
    let front = settings.of(lang);
    let workers = super::jobs(members.len());
    // read_inputs has the same no-debug and no-LTO preconditions as
    // standalone -O0. Keep implicit debug builds on their original path.
    let (level, size) = cc::opt_level(options).or_else(|| {
        (cc::flags(options)
            .map(|p| p.0)
            .filter(|f| f.starts_with("-O"))
            .last()
            == Some("-O0"))
        .then_some((0, forge::ir::OptSize::None))
    })?;
    let embed_ir = settings.embed_ir && level != 0;
    let usual_selector = level != 0 && cc::usual_selector(options);
    let limit = cc::timeout();
    if front.mode != Mode::Forge
        || front.clang.as_deref().is_some_and(|c| c != launch.compiler)
        || !safe_options(options)
        || !native::current_target_prefix_maps().is_empty()
        || native::OPAQUE_ENV.iter().any(|name| std::env::var_os(name).is_some())
        || limit.is_zero()
    {
        return None;
    }
    let started = SystemTime::now();
    let (mut inputs, headers) = read_inputs(launch, units, options, members)?;
    let independent = headers == Headers::Independent;
    let includes = match headers {
        Headers::Prefix(text) => text,
        // Bound the number of modules held ahead of backend compilation.
        Headers::Independent if inputs.len() <= workers * 8 => String::new(),
        Headers::Independent => return None,
    };
    let cache = root.join("pch");
    if includes.is_empty() {
        if inputs.len() <= workers {
            return None;
        }
    } else if lang != Lang::Cxx
        || !matches!(
            cc::flags(options).filter_map(|(f, _)| f.strip_prefix("-std=")).last(),
            Some("c++17" | "gnu++17" | "c++20" | "c++23" | "gnu++20" | "gnu++23")
        )
        || !cfg!(target_os = "macos")
    {
        return None;
    }
    let driver = launch.compiler();
    let sources: Vec<_> = inputs.iter().map(Input::source).collect();
    let mut argv = resolve(&driver, options, &sources)?;
    if level == 0 {
        argv.push("-disable-O0-optnone".into());
    }
    let key = command_key(&driver, options, &argv, &includes)?;
    let dir = cache.join(&key);
    let create = pch::worth_building(inputs.len(), workers);
    let recorded = dir.join("record").exists();
    let empty = !root.join(crate::store::STORE_VERSION).exists();
    let store = Store::new(root).without_exdev_note();
    // With no candidates and only one wave, start ordinary frontends as
    // soon as lookup begins. Never serialize a header on this path.
    let early = empty && !recorded && !create && !includes.is_empty() && inputs.len() <= workers;
    if !includes.is_empty() && !recorded && !create && !early && !dir.join("prefix.hpp").exists() {
        return None;
    }
    let search = if includes.is_empty() { None } else { Some(pch::Search::new(&argv, !recorded && empty && create)?) };
    let begin = Instant::now();
    let (proof, ahead, salt) = std::thread::scope(|s| {
        let salt = s.spawn(|| cc::salt(lang, launch.compiler, embed_ir));
        if independent {
            launch.say(&format!("{} independent Clang inputs", inputs.len()));
            let modules = independent_modules(&argv, &inputs, workers);
            return (Some((None, String::new())), Some(modules), salt.join().ok().flatten());
        }
        let ahead = early.then(|| {
            inputs
                .iter()
                .map(|input| {
                    let argv = &argv;
                    s.spawn(move || emit(argv, None, &[input.source()])?.pop())
                })
                .collect::<Vec<_>>()
        });
        let proof = if let Some(search) = search {
            pch::Prefix::prepare(&driver, options, &argv, &includes, &dir, scratch, search).map(|p| (Some(p), String::new()))
        } else {
            fingerprint(&driver, &argv).map(|id| (None, id))
        };
        let ahead = ahead.map(|handles| handles.into_iter().map(|h| h.join().ok().flatten()).collect::<Vec<_>>());
        (proof, ahead, salt.join().ok().flatten())
    });
    let (mut prefix, identity) = proof?;
    let salt = salt?;
    let closure = prefix.as_ref().map_or(identity.as_str(), |p| p.digest.as_str());
    let mut misses = Vec::new();
    let mut verified = None;
    let mut hits = Vec::new();
    for (n, input) in inputs.iter_mut().enumerate() {
        if ended() {
            break;
        }
        let object = if independent {
            let Some(ir) = &ahead.as_ref()?[n] else { continue };
            let mut h = Hasher::derive_key("forge cc independent module v1");
            h.field(ir);
            object_key(&key, &salt, &h.hex(), input)
        } else {
            object_key(&key, &salt, closure, input)
        };
        if input.compile.dep.is_some() {
            let Some(bytes) = replay(launch, input, scratch, prefix.as_ref(), &mut verified) else { continue };
            input.dependencies = Some(bytes);
        }
        let input = &*input;
        if !input.unchanged() {
            continue;
        }
        if native::restore(&store, &object, false, &input.compile.output, None, || input.unchanged() && prefix.as_ref().is_none_or(|p| p.unchanged())).is_some() {
            hits.push(input);
        } else if cc::known_bad(&store, &object, limit).is_none() {
            misses.push((input, object, n));
        }
    }
    let unchanged = |proof: Option<&pch::Prefix>| {
        !ended() && proof.is_none_or(|p| p.unchanged()) && command_key(&driver, options, &argv, &includes).as_ref() == Some(&key)
    };
    if !hits.is_empty() {
        if !unchanged(prefix.as_ref()) {
            return None;
        }
        for input in hits {
            if input.unchanged() && input.publish_dependencies().is_some() {
                native::log("cc-hit", input.source(), started, "batch");
                done[input.index] = Some(success(launch, input, "object from the cache"));
            }
        }
    }
    if misses.is_empty() || ended() {
        return Some(());
    }
    let pch = match &mut prefix {
        Some(_) if early => None,
        Some(p) => match p.acquire(&driver, options, misses.len(), workers) {
            Some((artifact, message)) => {
                launch.say(message);
                Some(artifact)
            }
            None if !pch::worth_building(misses.len(), workers) => None,
            None => return Some(()),
        },
        None => None,
    };
    let count = workers.min(misses.len());
    const MAX_BATCH: usize = 16;
    if ahead.is_none() {
        let batches: usize = (0..count).map(|lane| (misses.len() - lane).div_ceil(count).div_ceil(MAX_BATCH)).sum();
        launch.say(&format!("{} misses in {batches} Clang batches", misses.len()));
    }
    let stripe = |lane: usize, report: &std::sync::Mutex<Option<String>>| {
        let mut results = Vec::new();
        let stripe: Vec<_> = misses.iter().skip(lane).step_by(count).collect();
        for group in stripe.chunks(MAX_BATCH) {
            if ended() {
                break;
            }
            let start = if ahead.is_some() { begin } else { Instant::now() };
            let modules = if let Some(plain) = &ahead {
                group.iter().map(|(_, _, n)| plain[*n].clone()).collect::<Option<Vec<_>>>()
            } else {
                let sources: Vec<_> = group.iter().map(|(input, ..)| input.source()).collect();
                emit(&argv, pch.as_ref().map(|p| p.path.as_path()), &sources)
            };
            let Some(modules) = modules else { continue };
            // Attribute shared frontend time once across the stripe.
            let clang = start.elapsed() / group.len() as u32;
            for ((input, object, _), ir) in group.iter().copied().zip(modules) {
                if ended() {
                    break;
                }
                let backend = Instant::now();
                let work = Work { lang, level, size, usual_selector, ir, embed_ir, beside_gcc: false, local: Vec::new() };
                let compiled = cc::run_guarded(limit, move || cc::compile_ir(work), report);
                results.push((*input, object, compiled, clang + backend.elapsed(), clang));
            }
        }
        results
    };
    let results = cc::with_panic_report(|report| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..count).map(|i| scope.spawn(move || stripe(i, report))).collect();
            handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect::<Vec<_>>()
        })
    });
    if !unchanged(prefix.as_ref()) || pch.as_ref().is_some_and(|p| !p.unchanged()) {
        return Some(());
    }
    for (input, key, compiled, elapsed, clang) in results {
        if ended() || !input.unchanged() {
            continue;
        }
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(failure) => {
                // Skip only the speculative batch on subsequent builds. The
                // isolated alias still owns fallback, diagnostics and status.
                if failure.lasting {
                    cc::record_bad_keys(&store, [key], &cc::one_line(&failure.reason));
                }
                continue;
            }
        };
        let output = &input.compile.output;
        if input.publish_dependencies().is_none() || cc::write_object(output, &compiled.object).is_err() {
            continue;
        }
        let ms = elapsed.as_millis() as u64;
        let what = format!(
            "compiled by Forge in {ms} ms, of which Clang {} ms ({} bytes, {} of them the IR payload)",
            clang.as_millis(),
            compiled.object.len(),
            compiled.payload
        );
        native::log(if lang == Lang::Cxx { "cxx-forge" } else { "cc-forge" }, input.source(), started, "");
        native::save_object(&store, key, output, compiled.object, &[], ms);
        done[input.index] = Some(success(launch, input, &what));
    }
    Some(())
}

fn independent_modules(argv: &[String], inputs: &[Input], workers: usize) -> Vec<Option<String>> {
    let mut modules = vec![None; inputs.len()];
    let mut remaining = modules.as_mut_slice();
    std::thread::scope(|scope| {
        for lanes in (1..=workers).rev() {
            let first = inputs.len() - remaining.len();
            let (chunk, rest) = remaining.split_at_mut(remaining.len().div_ceil(lanes));
            remaining = rest;
            scope.spawn(move || {
                let mut args = argv.to_vec();
                args.push("-main-file-name".into());
                for (input, slot) in inputs[first..].iter().zip(chunk) {
                    if ended() {
                        break;
                    }
                    let Some(name) = Path::new(input.source())
                        .file_name()
                        .and_then(|s| s.to_str())
                    else {
                        continue;
                    };
                    args.push(name.to_owned());
                    *slot = emit(&args, None, &[input.source()]).and_then(|mut m| m.pop());
                    args.pop();
                }
            });
        }
    });
    modules
}

// Let Clang spell the user's targets, source and driver dependencies.
// The empty remap is internal, and does not change the main file's name.
// Certify the first reconstructed depfile against a full non-PCH replay
// before enabling the shortcut for this group.
fn replay(
    launch: &Launch<'_>,
    input: &Input,
    scratch: &Path,
    prefix: Option<&pch::Prefix>,
    verified: &mut Option<bool>,
) -> Option<Vec<u8>> {
    let c = &input.compile;
    let dep = c.dep.as_ref()?;
    let file = scratch.join(format!("replay-{}.d", input.index));
    let native = |empty| -> Option<Vec<u8>> {
        let mut cmd = launch.compiler();
        cmd.args(&c.preprocess).arg("-MF").arg(&file);
        if empty {
            cmd.args(["-Xclang", "-remap-file", "-Xclang"]).arg(format!("{};/dev/null", c.source));
        }
        let out = cmd.stdin(Stdio::null()).stdout(Stdio::null()).output().ok()?;
        if !out.status.success() || !out.stderr.is_empty() {
            return None;
        }
        fs::read(&file).ok()
    };
    let fast = || {
        let prefix = prefix?;
        if c.source.contains(';') || dep.targets.iter().any(|(_, v)| v.contains(['\n', '\r'])) {
            return None;
        }
        let skeleton = native(true)?;
        Some(prefix.replay(std::str::from_utf8(&skeleton).ok()?, dep)?.into_bytes())
    };
    match *verified {
        Some(true) => fast().or_else(|| native(false)),
        Some(false) => native(false),
        None => {
            let plain = native(false);
            *verified = Some(plain.is_some() && fast() == plain);
            plain
        }
    }
}

fn emit(argv: &[String], pch: Option<&Path>, sources: &[&str]) -> Option<Vec<String>> {
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    if let Some(pch) = pch {
        cmd.arg("-include-pch").arg(pch);
    }
    let out = cmd.args(["-o", "-"]).args(sources).stdin(Stdio::null()).output().ok()?;
    if !out.status.success() || !out.stderr.is_empty() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut parts = text.split("\n; ModuleID = ");
    let mut modules = Vec::new();
    for (n, source) in sources.iter().enumerate() {
        let part = parts.next()?;
        let body = if n == 0 { part.strip_prefix("; ModuleID = ")? } else { part };
        if !body.starts_with(&format!("'{source}'\nsource_filename = \"{source}\"\n")) {
            return None;
        }
        let end = if n + 1 == sources.len() { "" } else { "\n" };
        modules.push(format!("; ModuleID = {body}{end}"));
    }
    parts.next().is_none().then_some(modules)
}

// Native Hub misses keep their original compiler, manifest, and publication
// path. No wrapped entry, generated header or contract gets here.
#[cfg(target_os = "macos")]
pub(crate) struct NativePrefix {
    prefix: pch::Prefix,
    artifact: pch::Pch,
    includes: String,
}

#[cfg(target_os = "macos")]
impl NativePrefix {
    pub(crate) fn new<'a>(
        units: impl Iterator<Item = (&'a Command, &'a Path)>,
        explain: bool,
    ) -> Option<Self> {
        let units: Vec<_> = units.collect();
        let &(driver, first) = units.first()?;
        let options: Vec<_> = driver.get_args().map(|a| a.to_str().map(str::to_string)).collect::<Option<_>>()?;
        let args = options.strip_suffix(&[first.to_str()?.to_owned()])?;
        let options: Vec<_> = args.iter().filter(|a| *a != "-c").cloned().collect();
        if options.iter().any(|arg| arg == "-O0") || !safe_options(&options)
            || !options.iter().any(|a| a == "-std=c++23" || a == "-std=gnu++23")
            || native::OPAQUE_ENV.iter().any(|name| std::env::var_os(name).is_some())
        {
            return None;
        }
        let includes = prefix(&fs::read_to_string(first).ok()?)?;
        if includes.is_empty() {
            return None;
        }
        let mut sources = Vec::new();
        for (cmd, path) in units {
            if cmd.get_program() != driver.get_program()
                || !cmd.get_envs().eq(driver.get_envs())
                || !cmd.get_args().eq(args.iter().map(std::ffi::OsStr::new).chain([path.as_os_str()]))
                || prefix(&fs::read_to_string(path).ok()?)? != includes
            {
                return None;
            }
            sources.push(path.to_str()?);
        }
        let argv = resolve(driver, &options, &sources)?;
        let key = command_key(driver, &options, &argv, &includes)?;
        let dir = native::default_root().join("pch/hub").join(key);
        let create = pch::worth_building(sources.len(), 1);
        let recorded = dir.join("record").exists();
        if !recorded && !create {
            return None;
        }
        let tmp = crate::private_tmp::PrivateDir::new("hub-pch").ok()?;
        let mut prefix = pch::Prefix::prepare(driver, &options, &argv, &includes, &dir, tmp.path(), pch::Search::new(&argv, !recorded)?)?;
        let (artifact, what) = prefix.acquire(driver, &options, sources.len(), 1)?;
        if explain {
            crate::hub::jobs::note(format_args!("hub {what}"));
        }
        Some(Self { prefix, artifact, includes })
    }

    pub(crate) fn compile(&self, cmd: &Command, source: &Path, dep: &Path, output: &Path) -> bool {
        let attempt = || {
            let id = FileIdentity::from_path(source)?;
            if prefix(&fs::read_to_string(source).ok()?)? != self.includes || !self.artifact.unchanged() || !self.prefix.unchanged() {
                return None;
            }
            let out = compiler(cmd).args(cmd.get_args()).arg("-include-pch").arg(&self.artifact.path).stdin(Stdio::null()).output().ok()?;
            if !out.status.success()
                || !out.stdout.is_empty()
                || !out.stderr.is_empty()
                || !output.is_file()
                || !self.artifact.unchanged()
                || !self.prefix.unchanged()
                || FileIdentity::from_path(source)? != id
            {
                return None;
            }
            self.prefix.hub_dependencies(dep, source)
        };
        attempt().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_directives_use_the_isolated_path() {
        for directive in ["#line 42 \"generated.cpp\"", "  # /* source */ line 42", "# 42 \"generated.cpp\""] {
            for includes in ["", "#include <vector>\n"] {
                assert_eq!(prefix(&format!("{includes}{directive}\nint n = __LINE__;\n")), None, "{directive}");
            }
        }
        assert_eq!(prefix("// #line 42\nint line;\n").as_deref(), Some(""));
    }

    #[test]
    fn reject_ambiguous_commands_and_observable_prefixes() {
        for flags in [
            &["-include-pch", "explicit.pch"][..],
            &["-include", "macros.hpp"],
            &["-g"],
            &["-fmodules"],
            &["-DNAME=__DATE__"],
            &["-fdiagnostics-format=json"],
            &["-ffile-prefix-map=/tmp=/build"],
        ] {
            assert!(!safe_options(&flags.iter().copied().map(String::from).collect::<Vec<_>>()));
        }
        let includes = "#include <algorithm>\n#include <vector>\n";
        assert_eq!(prefix(&format!("{includes}static_assert(__COUNTER__ == 0);")).as_deref(), Some(includes));
        for body in [
            "#define X 0\n#include <vector>",
            "#include_next <vector>",
            "import foo;",
            "export module unit;",
            "__BASE_FILE__",
            "__TIME__",
            "__TIMESTAMP__",
            "__FILE__",
            "__DATE__",
            "#if __has_include(<other>)\n#endif",
        ] {
            assert_eq!(prefix(&format!("{includes}{body}")), None, "{body}");
        }
    }
}
