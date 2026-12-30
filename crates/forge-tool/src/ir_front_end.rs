//! What `forge blood`, `forge zig` and `forge swiftc` share: each runs a compiler that can
//! write its module as optimized LLVM IR, which Forge lowers
//! ([`forge_llvm_ir`]), compiles and stores.
//!
//! Forge's own options and mode, the compiler to run, the compilation of the
//! IR, the objects in the store, and the signals that stop a build.

use std::cmp::Reverse;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use forge::ir::OptSize;
use forge::ir::c_payload::{self, SourceLang};
use forge::{CompileOptions, FramePointers, InlinePolicy, OptLevel};
use forge_llvm_ir::lower::{FramePointerPolicy, LowerOptions, Lowered};

use crate::hash::{self, Hasher};
use crate::store::{self, Manifest, Method, Output, RestorePolicy, Store};

/// The stack of the thread that lowers and compiles a module.
const STACK: usize = 256 << 20;
/// How long Forge may take on one module (`FORGE_NATIVE_TIMEOUT` seconds
/// changes it) before the compiler compiles it.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// The compiler alone.
    Off,
    /// The compiler, with the store keeping its objects.
    Cache,
    /// `Cache`, and Forge's code generation.
    Forge,
}

impl Mode {
    pub(crate) fn from_name(name: &str) -> Option<Mode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Mode::Off),
            "cache" => Some(Mode::Cache),
            "forge" => Some(Mode::Forge),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Cache => "cache",
            Mode::Forge => "forge",
        }
    }
}

/// The mode the variable `name` asks for with `value`, and a note when it is
/// not one. Unset, it is `default`.
pub(crate) fn mode_from_env(name: &str, default: Mode, value: Option<&OsStr>) -> (Mode, Option<String>) {
    match value.map(OsStr::to_str) {
        None => (default, None),
        Some(Some(v)) if v.trim().is_empty() => (default, None),
        Some(Some(v)) => match Mode::from_name(v) {
            Some(mode) => (mode, None),
            None => (default, Some(format!("{name}={v} is not `off`, `cache` or `forge`: using `{}`", default.name()))),
        },
        Some(None) => (default, Some(format!("{name} is not Unicode: using `{}`", default.name()))),
    }
}

/// A mode flag takes priority over both spellings of a driver setting.
/// Missing and blank settings use the command's default. Preserve the
/// cache-only fallback and diagnostic for an invalid explicit setting.
pub(crate) fn driver_mode(flag: Option<Mode>, name: &str, alias: &str, default: Mode) -> Mode {
    if let Some(mode) = flag {
        return mode;
    }
    let Some((key, value)) = [name, alias].into_iter().find_map(|k| std::env::var_os(k).map(|v| (k, v))) else {
        return default;
    };
    if value.to_str().is_some_and(|s| s.trim().is_empty()) {
        return default;
    }
    let (mode, note) = mode_from_env(key, Mode::Cache, Some(&value));
    if let Some(note) = note {
        eprintln!("forge: note: {note}");
    }
    mode
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Args {
    pub(crate) mode: Option<Mode>,
    pub(crate) explain: bool,
    pub(crate) frontend: Option<String>,
    pub(crate) no_embed_ir: bool,
    /// The compiler's arguments, as given.
    pub(crate) rest: Vec<String>,
}

/// Forge's options come first. The first argument that is not one, and all
/// after it, are the compiler's. A `--` ends Forge's options and is dropped.
pub(crate) fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut parsed = Args::default();
    let mut i = 0;
    while let Some(arg) = args.get(i) {
        let Some(option) = arg.strip_prefix("--forge-") else {
            if arg == "--" {
                i += 1;
            }
            break;
        };
        let (name, inline) = match option.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (option, None),
        };
        let alone = inline.is_none();
        let mut value = |what: &str| match inline.clone() {
            Some(value) => Ok(value),
            None => {
                i += 1;
                args.get(i).cloned().ok_or_else(|| format!("--forge-{what} needs a value"))
            }
        };
        match name {
            "explain" if alone => parsed.explain = true,
            "no-embed-ir" if alone => parsed.no_embed_ir = true,
            "mode" => {
                let v = value("mode")?;
                parsed.mode = Some(Mode::from_name(&v).ok_or_else(|| format!("--forge-mode={v} is not `off`, `cache` or `forge`"))?);
            }
            "frontend" => parsed.frontend = Some(value("frontend")?).filter(|v| !v.is_empty()),
            _ => return Err(format!("unknown option `{arg}`")),
        }
        i += 1;
    }
    parsed.rest = args[i..].to_vec();
    Ok(parsed)
}

/// The words of a response file, as LLVM splits them on Unix.
pub(crate) fn gnu_words(text: &str) -> Option<Vec<String>> {
    let (mut words, mut word) = (Vec::new(), None::<String>);
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' | '\r' | '\n' => words.extend(word.take()),
            '\\' => word.get_or_insert_default().push(chars.next()?),
            '\'' | '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next()? {
                        end if end == c => break,
                        '\\' => word.push(chars.next()?),
                        c => word.push(c),
                    }
                }
            }
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    Some(words)
}

pub(crate) fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

/// Lines of `--forge-explain`, on stderr, after the name of the command.
#[derive(Clone, Copy)]
pub(crate) struct Say {
    pub(crate) on: bool,
    pub(crate) command: &'static str,
}

impl Say {
    pub(crate) fn line(self, what: fmt::Arguments) {
        if self.on {
            eprintln!("forge {}: {what}", self.command);
        }
    }
}

// ------------------------------------------------------------ the compiler

/// The compiler to run: `asked` (`--forge-frontend`, or the variable for it),
/// or `name` on PATH. A mise shim becomes the program mise says it runs: the
/// shim costs a process on each run, and fails where no version is active.
pub(crate) fn program(name: &str, asked: Option<&str>) -> PathBuf {
    let found = match asked {
        Some(path) if Path::new(path).components().count() > 1 => Some(PathBuf::from(path)),
        Some(name) => on_path(name),
        None => on_path(name),
    };
    let Some(found) = found else { return PathBuf::from(asked.unwrap_or(name)) };
    behind_mise_shim(&found).unwrap_or(found)
}

fn on_path(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(&file)).find(|path| path.is_file())
}

/// The program a mise shim runs, when `shim` is one (a link to `mise`) and
/// mise knows which.
fn behind_mise_shim(shim: &Path) -> Option<PathBuf> {
    let mise = fs::canonicalize(shim).ok()?;
    if mise.file_stem()? != "mise" || shim.file_stem()? == "mise" {
        return None;
    }
    let mut which = Command::new(&mise);
    which.arg("which").arg(shim.file_stem()?).stdin(Stdio::null()).stderr(Stdio::null());
    let out = crate::child::output(&mut which).ok().filter(|out| out.status.success())?;
    let real = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    (real.is_absolute() && real.is_file() && fs::canonicalize(&real).ok()? != mise).then_some(real)
}

/// Why Forge did not make the object.
pub(crate) enum Failure {
    /// The compiler died of a signal, or one came to stop the build: so does this
    /// command.
    Stopped(ExitStatus),
    /// Forge does not compile the module. `lasting`: it would not compile it
    /// the next time either.
    Refused { reason: String, lasting: bool },
}

pub(crate) fn refused(reason: String, lasting: bool) -> Failure {
    Failure::Refused { reason, lasting }
}

pub(crate) struct Compiled {
    pub(crate) object: Vec<u8>,
    pub(crate) functions: usize,
    /// The bytes of `.forge.ir` in the object.
    pub(crate) payload: usize,
    /// How long lowering and compiling the module took.
    pub(crate) took: Duration,
}

/// Runs `command` and collects its output. Once a signal has come to stop
/// the build ([`Signals`]), the status is that signal's.
pub(crate) fn output(command: &mut Command) -> io::Result<std::process::Output> {
    if let Some(status) = caught_signal() {
        return Ok(std::process::Output { status, stdout: Vec::new(), stderr: Vec::new() });
    }
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = crate::child::spawn(command)?;
    let waiting = Waiting::on(&child);
    let mut out = child.wait_with_output()?;
    drop(waiting);
    if let Some(status) = caught_signal() {
        out.status = status;
    }
    Ok(out)
}

/// What else than the module goes into the key of its object: forge itself,
/// and the settings of Forge's code generation.
/// `domain` keeps the salts of two commands apart.
pub(crate) fn salt(domain: &str) -> Option<String> {
    let mut h = Hasher::derive_key(domain);
    h.field(exe_digest()?);
    let mut vars: Vec<_> = std::env::vars_os()
        .filter_map(|(name, value)| Some((name.into_string().ok()?, value)))
        .filter(|(name, _)| name.starts_with("FORGE_") && crate::wrapper::keys_env(name))
        .collect();
    vars.sort_unstable();
    for (name, value) in vars {
        h.field(name);
        // Presence alone enables some options, even with a non-UTF-8 value.
        h.field(value.as_encoded_bytes());
    }
    Some(h.hex())
}

fn exe_digest() -> Option<String> {
    program_digest(&std::env::current_exe().ok()?)
}

/// The digest of the contents of the program at `path`.
#[cfg(unix)]
pub(crate) fn program_digest(path: &Path) -> Option<String> {
    let path = path.canonicalize().ok()?;
    crate::native_cache::binary_content_hash(&path, &mut fs::File::open(&path).ok()?)
}

/// Without the digest cache of Unix, the objects are not stored.
#[cfg(not(unix))]
pub(crate) fn program_digest(_: &Path) -> Option<String> {
    None
}

pub(crate) fn timeout() -> Duration {
    let asked = std::env::var("FORGE_NATIVE_TIMEOUT").ok().and_then(|v| v.trim().parse::<f64>().ok());
    asked.and_then(|s| Duration::try_from_secs_f64(s).ok()).unwrap_or(DEFAULT_TIMEOUT)
}

// ------------------------------------------------------------ compilation

/// Lowers and compiles the module the compiler of `lang` wrote, at Forge's
/// `level`.
pub(crate) fn compile(lang: SourceLang, ir: &str, level: u8, size: OptSize, embed: bool) -> Result<Compiled, String> {
    compile_with_policy(lang, ir, level, size, embed, inline_policy(size))
}

pub(crate) fn inline_policy(size: OptSize) -> InlinePolicy {
    match size {
        OptSize::None => InlinePolicy::Default,
        OptSize::Size => InlinePolicy::Size,
        OptSize::MinSize => InlinePolicy::MinSize,
    }
}

/// Recompiling a Swift caller after importing a leaf must make the same
/// inlining choices for its discardable weak definitions.
pub(crate) fn swift_inline_policy(policy: InlinePolicy) -> InlinePolicy {
    match policy {
        InlinePolicy::Default => InlinePolicy::FewCopies,
        other => other,
    }
}

pub(crate) fn compile_with_policy(lang: SourceLang, ir: &str, level: u8, size: OptSize, embed: bool, inline_policy: InlinePolicy) -> Result<Compiled, String> {
    compile_partition(lang, ir, level, size, embed, inline_policy).map(|p| p.compiled)
}

/// A Swift partition can require a different optimization level from its peers.
pub(crate) struct Partition {
    pub(crate) compiled: Compiled,
    pub(crate) swift_optnone: bool,
    /// Whether the object is one Forge made of the same IR before.
    #[cfg(unix)]
    pub(crate) stored: bool,
}

pub(crate) fn compile_partition(lang: SourceLang, ir: &str, level: u8, size: OptSize, embed: bool, inline_policy: InlinePolicy) -> Result<Partition, String> {
    compile_inner(lang, ir, level, size, embed, inline_policy, forge::PgoMode::Off, forge::TlsOptions::default())
        .map(|(partition, _)| partition)
}

#[cfg(unix)]
pub(crate) fn compile_profiled(
    lang: SourceLang,
    ir: &str,
    level: u8,
    size: OptSize,
    embed: bool,
    pgo: forge::PgoMode,
    tls: forge::TlsOptions,
) -> Result<(Compiled, forge::CompileStats), String> {
    compile_inner(lang, ir, level, size, embed, inline_policy(size), pgo, tls)
        .map(|(partition, stats)| (partition.compiled, stats))
}

#[allow(clippy::too_many_arguments)]
fn compile_inner(
    lang: SourceLang,
    ir: &str,
    level: u8,
    size: OptSize,
    embed: bool,
    inline_policy: InlinePolicy,
    pgo: forge::PgoMode,
    tls: forge::TlsOptions,
) -> Result<(Partition, forge::CompileStats), String> {
    let started = Instant::now();
    let mut module = forge_llvm_ir::parse_module(ir).map_err(|e| format!("LLVM IR: {e}"))?;
    // Swift's frontend has inlined what pays before it writes its IR, with one
    // copy of each accessor for each type.
    let compact = lang == SourceLang::C && module.module_flag("Swift Version").is_some();
    if compact {
        // The same source gives the declarations in an order that varies from
        // one run of the frontend to the next. The object must not.
        module.functions.sort_by_key(|f| f.is_declaration.then(|| f.name.as_name()));
    }
    let swift = if lang == SourceLang::C { crate::forge_swift::elf::Exports::take(&mut module) } else { Default::default() };
    // zig 0.17 writes the jump table of a labeled `switch` as an `indirectbr`.
    // Zig's runtime supplies some `fp128` math functions. Others depend
    // on the target's math library.
    let zig = lang == SourceLang::Zig;
    let options = LowerOptions { indirect_branches: zig, quad_math: zig, optimize_for_size: size != OptSize::None, ..LowerOptions::default() };
    // A Swift partition can contain a mix of optimized bodies and
    // `@_optimize(none)`. Keep the frontend's IR for the whole partition
    // at O0. No later LTO pass may import and optimize those bodies.
    let (lowered, swift_optnone) = match forge_llvm_ir::lower_module(&module, &options) {
        Ok(lowered) => (lowered, false),
        Err(forge_llvm_ir::LowerError::Unsupported(r))
            if lang == SourceLang::C && r.kind == forge_llvm_ir::ReasonKind::OptNone && module.module_flag("Swift Version").is_some() =>
        {
            (forge_llvm_ir::lower::lower_swift_at_o0(&module, &options).map_err(|e| e.to_string())?, true)
        }
        Err(e) => return Err(e.to_string()),
    };
    drop(module);
    let payload = match embed && !swift_optnone && swift.can_embed() {
        true => {
            use c_payload::Frames;
            let frames = match lowered.frame_pointers {
                _ if !lowered.triple.starts_with("x86_64") => Frames::MayOmit,
                FramePointerPolicy::MayOmit => Frames::MayOmit,
                FramePointerPolicy::NonLeaf => Frames::NonLeaf,
                FramePointerPolicy::Always => Frames::Always,
            };
            Some(c_payload::encode_with(&lowered.module, lang, level, size, frames, |_| {}).map_err(|e| format!("IR payload: {e}"))?)
        }
        false => None,
    };
    let payload_len = payload.as_ref().map_or(0, Vec::len);
    let Lowered { module, triple, frame_pointers, unwind_tables, defined_globals, stats, .. } = lowered;
    let opts = CompileOptions {
        triple,
        opt_level: match level {
            _ if swift_optnone => OptLevel::O0,
            0 => OptLevel::O0,
            1 => OptLevel::O1,
            2 => OptLevel::O2,
            _ => OptLevel::O3,
        },
        function_sections: true,
        // Two functions have two addresses.
        fold_identical: false,
        share_bodies: compact,
        inline_policy: if compact { swift_inline_policy(inline_policy) } else { inline_policy },
        frame_pointers: match frame_pointers {
            FramePointerPolicy::MayOmit => FramePointers::MayOmit,
            FramePointerPolicy::NonLeaf => FramePointers::NonLeaf,
            FramePointerPolicy::Always => FramePointers::Always,
        },
        ir_payload: payload,
        pgo,
        // Host Blood executables request immediate ELF binding. Use the
        // same encoding with a linker override: GOT calls remain valid
        // under lazy binding and a launcher cannot change a Forge object.
        eager_binding: lang == SourceLang::Blood && !tls.shared,
        tls,
        ..CompileOptions::default()
    };
    let object = if unwind_tables {
        forge::compile_module_with_stats(module, &opts)
    } else {
        forge::compile_module_without_unwind_tables_with_stats(module, &opts)
    };
    let (mut object, report) = object.map_err(|e| format!("code generation: {e}"))?;
    swift.finish(&mut object)?;
    check_defined(&object, &defined_globals)?;
    let compiled = Compiled { object, functions: stats.functions, payload: payload_len, took: started.elapsed() };
    Ok((Partition {
        compiled,
        swift_optnone,
        #[cfg(unix)]
        stored: false,
    }, report))
}

/// The objects Forge made, by the IR it made them of: an edit leaves the IR of
/// most files of a module as it was.
#[cfg(unix)]
pub(crate) struct ByIr {
    pub(crate) store: Arc<Store>,
    pub(crate) objects: &'static Objects,
    /// The [`salt`] of the command.
    pub(crate) salt: String,
}

#[cfg(unix)]
impl ByIr {
    /// What [`compile_partition`] makes of `ir`, from the store or in it.
    fn compile(&self, lang: SourceLang, ir: &str, level: u8, size: OptSize, embed: bool) -> Result<Partition, String> {
        let started = Instant::now();
        let mut h = Hasher::derive_key("forge store v2 object of LLVM IR");
        h.field(&self.salt);
        h.field([lang as u8, level, size as u8, embed as u8]);
        h.field(ir);
        let key = h.hex();
        if let Some(object) = self.objects.read(&self.store, &key) {
            return Ok(Partition { compiled: Compiled { object, functions: 0, payload: 0, took: started.elapsed() }, swift_optnone: false, stored: true });
        }
        let made = compile_partition(lang, ir, level, size, embed, inline_policy(size))?;
        if !made.swift_optnone {
            // (Without a place for it, the next build compiles again.)
            let _ = self.objects.put_ir(&self.store, &key, &made.compiled.object);
        }
        Ok(made)
    }
}

/// Ignore a temporary output name only when it is the path we gave to
/// the frontend. A real source_filename can supply the DWARF unit name.
#[cfg(unix)]
fn unnamed<'a>(ir: &'a str, path: &Path) -> &'a str {
    let Some(path) = path.to_str() else { return ir };
    let mut text = ir;
    for (prefix, quote) in [("; ModuleID = '", '\''), ("source_filename = \"", '"')] {
        if let Some((line, rest)) = text.split_once('\n')
            && line.strip_prefix(prefix).and_then(|s| s.strip_suffix(quote)) == Some(path)
        {
            text = rest;
        }
    }
    text
}

/// [`compile`] of several modules, `jobs` at a time, for a caller that bounds
/// the time of it all ([`guarded`]).
#[cfg(unix)]
pub(crate) fn compile_all(
    lang: SourceLang,
    modules: &[PathBuf],
    jobs: usize,
    (level, size): (u8, OptSize),
    embed: bool,
    known: Option<&ByIr>,
) -> Vec<Result<Partition, String>> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Mutex<Option<Result<Partition, String>>>> = modules.iter().map(|_| Mutex::new(None)).collect();
    let work = || {
        while let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            && let Some(path) = modules.get(at)
        {
            // Swift WMO can write hundreds of IR files. Keep only the
            // partitions workers are currently compiling in memory.
            let done = std::panic::catch_unwind(|| {
                let ir = fs::read_to_string(path).map_err(|e| format!("the LLVM IR: {e}"))?;
                let ir = unnamed(&ir, path);
                match known {
                    Some(known) => known.compile(lang, ir, level, size, embed),
                    None => compile_partition(lang, ir, level, size, embed, inline_policy(size)),
                }
            });
            let done = done.unwrap_or_else(|payload| {
                let message = payload.downcast_ref::<String>().cloned().or_else(|| payload.downcast_ref::<&str>().map(|m| m.to_string()));
                // Dropping it can panic again.
                std::mem::forget(payload);
                Err(format!("panic: {}", message.unwrap_or_default()))
            });
            if let Ok(mut place) = results[at].lock() {
                *place = Some(done);
            }
        }
    };
    std::thread::scope(|scope| {
        // This thread is one of them.
        for _ in 1..jobs.min(modules.len()) {
            let _ = std::thread::Builder::new().name("forge-ir".into()).stack_size(STACK).spawn_scoped(scope, work);
        }
        work();
    });
    results.into_iter().map(|r| r.into_inner().ok().flatten().unwrap_or_else(|| Err("it did not run".into()))).collect()
}

/// The object must define the global symbols the module does: a difference
/// is a bug of the lowerer or of the code generator.
fn check_defined(object: &[u8], expected: &[String]) -> Result<(), String> {
    use object::{Object as _, ObjectSymbol as _};
    let file = object::File::parse(object).map_err(|e| format!("symbols: {e}"))?;
    let macho = file.format() == object::BinaryFormat::MachO;
    let defined: std::collections::BTreeSet<&str> =
        file.symbols().filter(|s| s.is_global() && !s.is_undefined()).filter_map(|s| s.name().ok()).collect();
    let missing: Vec<&String> = expected
        .iter()
        .filter(|name| {
            let decorated = match name.strip_prefix('\x01') {
                Some(exact) => exact.to_string(),
                None if macho => format!("_{name}"),
                None => name.to_string(),
            };
            !defined.contains(decorated.as_str())
        })
        .take(4)
        .collect();
    match missing.is_empty() {
        true => Ok(()),
        false => Err(format!("symbols: the object does not define {missing:?}")),
    }
}

/// How often [`guarded`] looks for a signal that stops the build.
const POLL: Duration = Duration::from_millis(50);

/// Runs `work` in a thread of its own, for at most `limit`, and until a
/// signal comes to stop the build. A panic is a refusal like another, and
/// prints nothing.
pub(crate) fn guarded<T: Send + 'static>(limit: Duration, work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, Failure> {
    let message = Arc::new(Mutex::new(None::<String>));
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new({
        let message = message.clone();
        move |info| {
            if let Ok(mut first) = message.lock() {
                first.get_or_insert_with(|| info.to_string());
            }
        }
    }));
    let (done, result) = mpsc::channel();
    let thread = std::thread::Builder::new().name("forge-ir".into()).stack_size(STACK).spawn(move || {
        let _ = done.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)));
    });
    let deadline = Instant::now() + limit;
    let result = match thread {
        Err(e) => Err(refused(format!("no thread: {e}"), false)),
        Ok(_) => loop {
            if let Some(status) = caught_signal() {
                break Err(Failure::Stopped(status));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            match result.recv_timeout(left.min(POLL)) {
                Ok(Ok(result)) => break result.map_err(|reason| refused(reason, true)),
                Ok(Err(payload)) => {
                    // Dropping it can panic again.
                    std::mem::forget(payload);
                    let message = message.lock().ok().and_then(|mut m| m.take()).unwrap_or_default();
                    break Err(refused(format!("panic: {message}"), true));
                }
                Err(mpsc::RecvTimeoutError::Timeout) if !left.is_zero() => {}
                Err(_) => break Err(refused(format!("more than {} s", limit.as_secs_f64()), false)),
            }
        },
    };
    std::panic::set_hook(hook);
    result
}

pub(crate) fn write_object(output: &Path, object: &[u8]) -> io::Result<()> {
    let temp = store::temp_sibling(output);
    let written = fs::write(&temp, object).and_then(|()| fs::rename(&temp, output));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

/// The bytes of the file at `path`, when it is a file of `len` bytes.
fn read_same_size(path: &Path, len: u64) -> Option<Vec<u8>> {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() == len).then(|| fs::read(path).ok())?
}

/// The same as [`write_object`], but a file that has these bytes already stays
/// as it is, with its time: a build system has no reason to link again.
pub(crate) fn write_changed(output: &Path, bytes: &[u8]) -> io::Result<()> {
    match read_same_size(output, bytes.len() as u64) {
        Some(old) if old == bytes => Ok(()),
        _ => write_object(output, bytes),
    }
}

// ------------------------------------------------------------------ store

/// How a command names its objects in the store.
pub(crate) struct Objects {
    pub(crate) crate_name: &'static str,
    pub(crate) output: &'static str,
    /// The name the manifest says who compiled the object under: `Forge`, or
    /// the compiler when Forge did not.
    pub(crate) made_by: &'static str,
    pub(crate) compiler: &'static str,
    /// Sets the keys of the records of [`Objects::record_bad`] apart.
    pub(crate) bad: &'static str,
}

impl Objects {
    /// Puts the newest object stored under `key` at `dest`, and says who
    /// compiled it, and what the compiler said of it on stderr.
    pub(crate) fn restore(&self, store: &Store, key: &str, dest: &Path) -> Option<(String, Vec<u8>)> {
        self.restore_all(store, key, &[(self.output.into(), dest.to_path_buf())], |_| false)
    }

    /// The same for an entry of several files, each at the place `dests` has
    /// for its name: all of them, or none when one cannot be read. A file that
    /// `stays` is left as it is when it has the stored bytes already.
    pub(crate) fn restore_all(&self, store: &Store, key: &str, dests: &[(String, PathBuf)], stays: fn(&Path) -> bool) -> Option<(String, Vec<u8>)> {
        let mut found: Vec<(PathBuf, Manifest)> = store.manifests(key).collect();
        found.sort_by_key(|(_, manifest)| Reverse(manifest.created));
        found.into_iter().find_map(|(path, manifest)| {
            if manifest.outputs.len() != dests.len() || manifest.outputs.iter().zip(dests).any(|(output, (name, _))| output.rel != *name) {
                return None;
            }
            let said = store.read_replay(&manifest.stderr).ok()?;
            let staged: Vec<_> = manifest
                .outputs
                .iter()
                .zip(dests)
                .map(|(output, (_, dest))| {
                    if stays(dest) && read_same_size(dest, output.size).is_some_and(|old| hash::matches(&old, &output.sha)) {
                        return Some(None);
                    }
                    store.stage_output_with_policy(output, dest.clone(), &mut Vec::new(), RestorePolicy::NoHardlink, None).ok().map(Some)
                })
                .collect::<Option<_>>()?;
            for (staged, output) in staged.into_iter().zip(&manifest.outputs) {
                // (Like a clone, a file that stays takes no room.)
                let method = staged.map_or(Some(Method::Clone), |staged| Some(staged.publish_with_metadata().ok()?.1))?;
                store.log_stat("hit", output.size, 0, method);
            }
            store.touch(&path);
            let by = manifest.env.iter().find(|(name, _)| name == self.made_by).and_then(|(_, by)| by.clone());
            Some((by.unwrap_or_else(|| self.compiler.into()), said))
        })
    }

    /// A single unambiguous Forge result for this IR. The input key is
    /// repeated in the manifest so a misplaced entry is a miss too.
    #[cfg(unix)]
    fn read(&self, store: &Store, key: &str) -> Option<Vec<u8>> {
        let mut entries = store.manifests(key);
        let (path, manifest) = entries.next()?;
        if entries.next().is_some() {
            eprintln!("forge: conflicting objects for IR key {key}, recompiling");
            return None;
        }
        let [(kind, input)] = manifest.inputs.as_slice() else { return None };
        let [(name, Some(by))] = manifest.env.as_slice() else { return None };
        let [output] = manifest.outputs.as_slice() else { return None };
        if manifest.crate_name != self.crate_name || kind != "llvm-ir" || input != key
            || name != self.made_by || by != "Forge" || output.rel != self.output || output.exec
            || path.file_name()? != OsStr::new(&output.sha)
        {
            return None;
        }
        let object = store.read_blob(&output.sha).ok()?;
        if object.len() as u64 != output.size {
            return None;
        }
        store.touch(&path);
        Some(object)
    }

    #[cfg(unix)]
    fn put_ir(&self, store: &Store, key: &str, object: &[u8]) -> io::Result<bool> {
        self.put_entry(store, key, &[(self.output.into(), object)], "Forge", b"", vec![("llvm-ir".into(), key.into())])
    }

    /// Keeps `object` under `key`, with what its compiler `said` on stderr.
    /// `false`: a collection of the store holds its lock, and keeps it out.
    pub(crate) fn put(&self, store: &Store, key: &str, object: &[u8], by: &str, said: &[u8]) -> io::Result<bool> {
        self.put_all(store, key, &[(self.output.into(), object)], by, said)
    }

    /// Store the entire job from captured buffers. The destinations serve
    /// only to identify the outputs, never as sources of their bytes.
    #[cfg(unix)]
    pub(crate) fn put_outputs(
        &self, store: &Store, key: &str, outputs: &[(String, PathBuf)], bytes: &[Vec<u8>], by: &str, said: &[u8],
    ) -> io::Result<bool> {
        if outputs.len() != bytes.len() {
            return Err(io::Error::other("incomplete set of outputs"));
        }
        let files: Vec<_> = outputs.iter().zip(bytes).map(|((name, _), data)| (name.clone(), data.as_slice())).collect();
        self.put_all(store, key, &files, by, said)
    }

    /// The same for an entry of several files, under the store's lock: the
    /// blobs, then the manifest that names them.
    pub(crate) fn put_all(&self, store: &Store, key: &str, files: &[(String, &[u8])], by: &str, said: &[u8]) -> io::Result<bool> {
        self.put_entry(store, key, files, by, said, Vec::new())
    }

    fn put_entry(&self, store: &Store, key: &str, files: &[(String, &[u8])], by: &str, said: &[u8], inputs: Vec<(String, String)>) -> io::Result<bool> {
        let Some(_lock) = store.write_lock()? else { return Ok(false) };
        let mut outputs = Vec::with_capacity(files.len());
        for (name, bytes) in files {
            outputs.push(Output { rel: name.clone(), sha: store.ingest_bytes(bytes)?, size: bytes.len() as u64, exec: false });
        }
        // Entries of one key that differ stay apart.
        let id = match outputs.as_slice() {
            [output] => output.sha.clone(),
            _ => hash::hex_of(outputs.iter().map(|o| o.sha.as_str()).collect::<Vec<_>>().join(",").as_bytes()),
        };
        let manifest = Manifest {
            crate_name: self.crate_name.into(),
            created: store::now_secs(),
            inputs,
            env: vec![(self.made_by.into(), Some(by.into()))],
            outputs,
            stderr: store.ingest_replay(said)?,
            ..Manifest::default()
        };
        store.write_manifest(key, &id, &manifest)?;
        Ok(true)
    }

    /// The key of the record that says Forge does not compile the module whose
    /// object would have `key`.
    fn bad_key(&self, key: &str) -> String {
        hash::hex_of(format!("{key}.{}", self.bad).as_bytes())
    }

    /// Why Forge did not compile the module the last time, if it did not.
    pub(crate) fn known_bad(&self, store: &Store, key: &str) -> Option<String> {
        store.manifests(&self.bad_key(key)).find_map(|(path, manifest)| {
            let reason = String::from_utf8(store.read_replay(&manifest.stderr).ok()?).ok()?;
            store.touch(&path);
            Some(reason)
        })
    }

    /// A manifest without outputs, which `forge store gc` removes like the others
    /// when nothing uses it any more.
    pub(crate) fn record_bad(&self, store: &Store, key: &str, reason: &str) -> io::Result<()> {
        let Some(_lock) = store.write_lock()? else { return Ok(()) };
        let stderr = store.ingest_replay(reason.as_bytes())?;
        let manifest = Manifest { crate_name: self.crate_name.into(), created: store::now_secs(), stderr, ..Manifest::default() };
        store.write_manifest(&self.bad_key(key), &hash::hex_of(reason.as_bytes()), &manifest)
    }
}

// --------------------------------------------------------------- processes

/// Replaces this process with `command` (Unix), or runs it and returns its
/// exit code.
pub(crate) fn run(mut command: Command) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let error = command.exec();
        not_run(&command, &error)
    }
    #[cfg(not(unix))]
    match crate::child::status(&mut command) {
        Ok(status) => exit_code(status),
        Err(e) => not_run(&command, &e),
    }
}

pub(crate) fn not_run(command: &Command, error: &io::Error) -> i32 {
    eprintln!("forge: cannot run {}: {error}", command.get_program().to_string_lossy());
    if error.kind() == io::ErrorKind::NotFound { 127 } else { 126 }
}

/// Runs `command`, which shares the terminal, to its end. Once a signal has
/// come to stop the build ([`Signals`]), the status is that signal's.
pub(crate) fn spawn_and_wait(command: &mut Command) -> io::Result<ExitStatus> {
    spawn_and_wait_with(command, || {})
}

/// Do independent bookkeeping while the child runs, with signal forwarding
/// installed before the work starts. Callers must still check the exit status.
pub(crate) fn spawn_and_wait_with(command: &mut Command, work: impl FnOnce()) -> io::Result<ExitStatus> {
    if let Some(status) = caught_signal() {
        return Ok(status);
    }
    let mut child = crate::child::spawn(command)?;
    let waiting = Waiting::on(&child);
    work();
    let status = child.wait()?;
    drop(waiting);
    Ok(caught_signal().unwrap_or(status))
}

/// The signals that stop a build.
#[cfg(unix)]
const STOPPING: [libc::c_int; 4] = [libc::SIGINT, libc::SIGQUIT, libc::SIGTERM, libc::SIGHUP];
/// The first of them [`Signals`] caught, or 0.
#[cfg(unix)]
static CAUGHT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
/// The most children this process waits for at once.
pub(crate) const CHILDREN: usize = 16;
/// The children this process waits for (0: a free place).
#[cfg(unix)]
static CHILD: [std::sync::atomic::AtomicI32; CHILDREN] = [const { std::sync::atomic::AtomicI32::new(0) }; CHILDREN];

#[cfg(unix)]
extern "C" fn on_signal(signal: libc::c_int) {
    use std::sync::atomic::Ordering;
    // The code the signal interrupts may be about to read `errno`.
    let errno = errno_location();
    // SAFETY: `errno` of this thread.
    let saved = unsafe { *errno };
    let _ = CAUGHT.compare_exchange(0, signal, Ordering::SeqCst, Ordering::SeqCst);
    // The terminal's interrupts reach the child already; what was sent to
    // this process only is passed on, so the child is never left behind.
    if signal == libc::SIGTERM || signal == libc::SIGHUP {
        for child in &CHILD {
            let pid = child.load(Ordering::SeqCst);
            if pid > 0 {
                // SAFETY: `kill` is async-signal-safe.
                unsafe { libc::kill(pid, signal) };
            }
        }
    }
    // SAFETY: as above.
    unsafe { *errno = saved };
}

/// Where this thread's `errno` is.
#[cfg(unix)]
fn errno_location() -> *mut libc::c_int {
    // SAFETY: no precondition; async-signal-safe.
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    return unsafe { libc::__error() };
    #[cfg(any(target_os = "android", target_os = "netbsd", target_os = "openbsd"))]
    return unsafe { libc::__errno() };
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "android", target_os = "netbsd", target_os = "openbsd")))]
    return unsafe { libc::__errno_location() };
}

/// While it lives, a signal that stops a build does not end this process at
/// once: it is noted, the children this process waits for end with it, and the
/// build stops at its next step, so its temporary directory goes before the
/// signal ends the process ([`exit_code`]). A signal ignored already stays
/// ignored, with no moment in between where it would be caught.
pub(crate) struct Signals {
    /// The dispositions [`on_signal`] replaced.
    #[cfg(unix)]
    saved: Vec<(libc::c_int, libc::sigaction)>,
}

impl Signals {
    pub(crate) fn catch() -> Signals {
        #[cfg(unix)]
        {
            CAUGHT.store(0, std::sync::atomic::Ordering::SeqCst);
            let saved = STOPPING.iter().filter_map(|&signal| Some((signal, replace_unless_ignored(signal)?)));
            Signals { saved: saved.collect() }
        }
        #[cfg(not(unix))]
        Signals {}
    }
}

/// Has [`on_signal`] handle `signal`, and returns how it was handled before:
/// nothing when it is ignored, which is asked first and left as it is.
#[cfg(unix)]
fn replace_unless_ignored(signal: libc::c_int) -> Option<libc::sigaction> {
    // SAFETY: all zeros is a valid `sigaction`, with an empty mask. The first
    // call only reads the disposition; the handler only uses atomics, `errno`
    // and `kill`.
    unsafe {
        let mut previous: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(signal, std::ptr::null(), &mut previous) != 0 || previous.sa_sigaction == libc::SIG_IGN {
            return None;
        }
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        (libc::sigaction(signal, &action, std::ptr::null_mut()) == 0).then_some(previous)
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        #[cfg(unix)]
        for (signal, previous) in &self.saved {
            // SAFETY: puts back the dispositions read in `catch`.
            unsafe { libc::sigaction(*signal, previous, std::ptr::null_mut()) };
        }
    }
}

/// The status of a process the signal [`Signals`] caught would have ended.
pub(crate) fn caught_signal() -> Option<ExitStatus> {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        let signal = CAUGHT.load(std::sync::atomic::Ordering::SeqCst);
        (signal != 0).then(|| ExitStatus::from_raw(signal))
    }
    #[cfg(not(unix))]
    None
}

/// Notes a child this process waits for, for [`Signals`].
pub(crate) struct Waiting {
    #[cfg(unix)]
    pid: i32,
}

impl Waiting {
    pub(crate) fn on(child: &Child) -> Waiting {
        #[cfg(unix)]
        {
            use std::sync::atomic::Ordering::SeqCst;
            let pid = child.id() as i32;
            let _ = CHILD.iter().find(|place| place.compare_exchange(0, pid, SeqCst, SeqCst).is_ok());
            // A signal that came before the child had its place.
            let signal = CAUGHT.load(SeqCst);
            if signal == libc::SIGTERM || signal == libc::SIGHUP {
                // SAFETY: the child is not reaped yet, so the id is its own.
                unsafe { libc::kill(pid, signal) };
            }
            Waiting { pid }
        }
        #[cfg(not(unix))]
        {
            let _ = child;
            Waiting {}
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::sync::atomic::Ordering::SeqCst;
            let _ = CHILD.iter().find(|place| place.compare_exchange(self.pid, 0, SeqCst, SeqCst).is_ok());
        }
    }
}

/// Whether a signal that stops a build ended the child: the command stops
/// too, rather than compile again.
pub(crate) fn stopped(status: ExitStatus) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        status.signal().is_some_and(|s| [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT, libc::SIGKILL].contains(&s))
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        false
    }
}

/// The exit code of a child. One a signal ended dies of the same signal
/// here when that is a termination, so the shell sees what it would have
/// seen without Forge.
pub(crate) fn exit_code(status: ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::io::Write as _;
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(signal) = status.signal() {
            if [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT, libc::SIGPIPE, libc::SIGKILL].contains(&signal) {
                let _ = io::stderr().flush();
                // SAFETY: restores the default action, then signals this process.
                unsafe {
                    libc::signal(signal, libc::SIG_DFL);
                    libc::kill(libc::getpid(), signal);
                }
            }
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn swift_inlining_preserves_explicit_size_policies() {
        assert_eq!(swift_inline_policy(InlinePolicy::Default), InlinePolicy::FewCopies);
        assert_eq!(swift_inline_policy(InlinePolicy::Size), InlinePolicy::Size);
        assert_eq!(swift_inline_policy(InlinePolicy::MinSize), InlinePolicy::MinSize);
    }

    #[cfg(unix)]
    #[test]
    fn codegen_salt_includes_non_utf8_settings() {
        use std::os::unix::ffi::OsStrExt as _;
        const PROBE: &str = "TEST_CODEGEN_SALT";
        if std::env::var_os(PROBE).is_some() {
            println!("salt={}", salt("test codegen settings").unwrap());
            return;
        }
        let value = |setting: Option<&[u8]>| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "ir_front_end::tests::codegen_salt_includes_non_utf8_settings", "--nocapture"])
                .env(PROBE, "1").env_remove("FORGE_RBP_GPR");
            if let Some(bytes) = setting {
                cmd.env("FORGE_RBP_GPR", OsStr::from_bytes(bytes));
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap().lines().find_map(|s| s.strip_prefix("salt=")).unwrap().to_string()
        };
        let keys = [value(None), value(Some(b"")), value(Some(b"\xff")), value(Some(b"\xfe"))];
        assert_eq!(keys.iter().collect::<std::collections::BTreeSet<_>>().len(), keys.len(), "{keys:?}");
    }

    #[cfg(unix)]
    #[test]
    fn swift_source_names_survive_cold_and_warm_ir_compilations() {
        use object::{Object as _, ObjectSection as _};
        let dir = crate::private_tmp::PrivateDir::new("source-name").unwrap();
        let store = Arc::new(Store::open(dir.path()).unwrap());
        const OBJECTS: Objects = Objects { crate_name: "swift", output: "swift-module", made_by: "BY", compiler: "unknown", bad: "bad" };
        let known = ByIr { store, objects: &OBJECTS, salt: "test".into() };
        let compile = |name: &str, embed, cache| {
            let path = dir.path().join("partition.ll");
            let ir = format!(r#"; ModuleID = '{}'
source_filename = "{name}"
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx15.0.0"
define swiftcc void @f() !dbg !2 {{
  ret void, !dbg !3
}}
!llvm.module.flags = !{{!4}}
!llvm.dbg.cu = !{{!0}}
!0 = distinct !DICompileUnit(language: DW_LANG_Swift, file: !1, producer: "swiftc", isOptimized: true, runtimeVersion: 6, emissionKind: FullDebug)
!1 = !DIFile(filename: "", directory: "/src")
!2 = distinct !DISubprogram(name: "f", linkageName: "f", scope: !1, file: !1, line: 3, unit: !0)
!3 = !DILocation(line: 4, column: 2, scope: !2)
!4 = !{{i32 1, !"Swift Version", i32 7}}
"#, path.display());
            fs::write(&path, ir).unwrap();
            let p = compile_all(SourceLang::C, &[path], 1, (3, OptSize::None), embed, cache).pop().unwrap().unwrap();
            (p.stored, p.compiled.object)
        };
        for embed in [false, true] {
            for name in ["Meaningful.swift", "Another.swift"] {
                let (_, plain) = compile(name, embed, None);
                let file = object::File::parse(&*plain).unwrap();
                let strings = file.section_by_name("__debug_str").unwrap().data().unwrap();
                assert!(strings.split(|&c| c == 0).any(|s| s == name.as_bytes()));
                assert_eq!(forge::read_ir_payload(&plain).is_some(), embed);
                for hit in [false, true] {
                    let (stored, object) = compile(name, embed, Some(&known));
                    assert_eq!(stored, hit, "{name}");
                    assert!(plain == object, "{name}: different object with store, embed={embed}, hit={hit}");
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn ir_entries_must_identify_one_matching_forge_object() {
        const OBJECTS: Objects = Objects { crate_name: "swift", output: "swift-module", made_by: "BY", compiler: "unknown", bad: "bad" };
        let dir = crate::private_tmp::PrivateDir::new("ir-manifest").unwrap();
        let store = Store::open(dir.path()).unwrap();
        let key = hash::hex_of(b"IR");
        let put = |bytes: &[u8]| assert!(OBJECTS.put_ir(&store, &key, bytes).unwrap());
        put(b"one");
        assert_eq!(OBJECTS.read(&store, &key).unwrap(), b"one");
        let (path, original) = store.manifests(&key).next().unwrap();
        let id = &original.outputs[0].sha;
        let other = hash::hex_of(b"unrelated");
        let mut accepted = Vec::new();
        for change in ["language", "producer", "size", "name", "key", "multiple"] {
            let mut m = original.clone();
            fs::remove_file(&path).unwrap();
            let (mut input, mut file) = (&key, id);
            match change {
                "language" => m.crate_name = "other".into(),
                "producer" => m.env[0].1 = Some("swiftc".into()),
                "size" => m.outputs[0].size += 1,
                "name" => file = &other,
                "key" => input = &other,
                "multiple" => put(b"two"),
                _ => unreachable!(),
            }
            store.write_manifest(input, file, &m).unwrap();
            if OBJECTS.read(&store, input).is_some() {
                accepted.push(change);
            }
            for (p, _) in store.manifests(input) {
                fs::remove_file(p).unwrap();
            }
            store.write_manifest(&key, id, &original).unwrap();
        }
        assert!(accepted.is_empty(), "accepted {accepted:?}");
    }

    #[cfg(unix)]
    #[test]
    fn only_the_same_ir_and_options_give_a_stored_object() {
        const OBJECTS: Objects = Objects { crate_name: "swift", output: "swift-object", made_by: "BY", compiler: "unknown", bad: "bad" };
        let dir = crate::private_tmp::PrivateDir::new("by-ir").unwrap();
        let store = Arc::new(Store::open(dir.path()).unwrap());
        let make = |salt: &str, (file, by): (&str, u32), level, size, embed| {
            let path = dir.path().join(file);
            let file = path.to_str().unwrap();
            let ir = format!(
                "; ModuleID = '{file}'\nsource_filename = \"{file}\"\ntarget datalayout = \"e-m:o-i64:64-i128:128-n32:64-S128\"\ntarget triple = \"arm64-apple-macosx15.0.0\"\n\ndefine i32 @f(i32 %a) {{\n  %b = mul i32 %a, {by}\n  ret i32 %b\n}}\n"
            );
            fs::write(&path, ir).unwrap();
            let known = ByIr { store: store.clone(), objects: &OBJECTS, salt: salt.into() };
            let cache = (!salt.is_empty()).then_some(&known);
            let made = compile_all(SourceLang::C, &[path], 1, (level, size), embed, cache).pop().unwrap().unwrap();
            (made.stored, made.compiled.object)
        };
        let (stored, object) = make("a", ("0.ll", 3), 3, OptSize::None, true);
        assert!(!stored);
        assert!(make("", ("1.ll", 3), 3, OptSize::None, true).1 == object);
        assert!(make("a", ("7.ll", 3), 3, OptSize::None, true) == (true, object));
        for (what, (stored, _)) in [
            ("forge", make("b", ("0.ll", 3), 3, OptSize::None, true)),
            ("IR", make("a", ("0.ll", 5), 3, OptSize::None, true)),
            ("level", make("a", ("0.ll", 3), 2, OptSize::None, true)),
            ("size", make("a", ("0.ll", 3), 3, OptSize::Size, true)),
            ("payload", make("a", ("0.ll", 3), 3, OptSize::None, false)),
        ] {
            assert!(!stored, "another {what}");
        }
    }

    #[test]
    fn forge_options_come_first() {
        let parsed = parse_args(&strings(&["--forge-mode", "cache", "--forge-explain", "--forge-frontend=/z/zig", "build-obj", "--forge-explain"])).unwrap();
        assert_eq!(parsed.mode, Some(Mode::Cache));
        assert!(parsed.explain && !parsed.no_embed_ir);
        assert_eq!(parsed.frontend.as_deref(), Some("/z/zig"));
        assert_eq!(parsed.rest, ["build-obj", "--forge-explain"]);
        let parsed = parse_args(&strings(&["--forge-no-embed-ir", "--forge-mode=OFF", "--", "--forge-x"])).unwrap();
        assert_eq!((parsed.mode, parsed.no_embed_ir, parsed.rest), (Some(Mode::Off), true, strings(&["--forge-x"])));
        for bad in [&["--forge-mode=on"][..], &["--forge-mode"], &["--forge-frontend"], &["--forge-what"], &["--forge-explain=1"]] {
            assert!(parse_args(&strings(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn modes_of_the_environment() {
        let mode = |value: Option<&str>| mode_from_env("FORGE_X", Mode::Cache, value.map(OsStr::new));
        assert_eq!(mode(None), (Mode::Cache, None));
        assert_eq!(mode(Some(" ")), (Mode::Cache, None));
        assert_eq!(mode(Some("Forge")), (Mode::Forge, None));
        assert_eq!(mode(Some("off")), (Mode::Off, None));
        let (mode, note) = mode(Some("yes"));
        assert_eq!(mode, Mode::Cache);
        let note = note.unwrap();
        assert!(note.contains("FORGE_X=yes") && note.contains("using `cache`"), "{note}");
    }

    /// Only the Zig frontend enables calls to `fp128` math functions.
    #[test]
    fn quad_math_functions_are_for_zig() {
        let header = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                      target triple = \"aarch64-unknown-linux-gnu\"\n";
        let floor = "declare fp128 @llvm.floor.f128(fp128)\ndefine fp128 @f(fp128 %x) {\n  %r = call fp128 @llvm.floor.f128(fp128 %x)\n  ret fp128 %r\n}\n";
        let rem = "define fp128 @f(fp128 %x, fp128 %y) {\n  %r = frem fp128 %x, %y\n  ret fp128 %r\n}\n";
        let add = "define fp128 @f(fp128 %x, fp128 %y) {\n  %r = fadd fp128 %x, %y\n  ret fp128 %r\n}\n";
        for (body, only_zig) in [(floor, true), (rem, true), (add, false)] {
            let compiles = |lang| compile(lang, &format!("{header}{body}"), 2, OptSize::None, false).map(|_| ());
            assert_eq!(compiles(SourceLang::Zig), Ok(()), "{body}");
            for lang in [SourceLang::C, SourceLang::Cxx, SourceLang::Rust] {
                assert_eq!(compiles(lang).is_err(), only_zig, "{}: {body}", lang.name());
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_mise_shim_becomes_the_program_it_runs() {
        let dir = store::test_dir("forge-ir-mise").canonicalize().unwrap();
        let (mise, shim, zig) = (dir.join("mise"), dir.join("shims/zig"), dir.join("zig-0.16/zig"));
        fs::create_dir_all(shim.parent().unwrap()).unwrap();
        fs::create_dir_all(zig.parent().unwrap()).unwrap();
        fs::write(&zig, "").unwrap();
        // Written by a child: no fork of another test inherits a writable
        // descriptor of it (`ETXTBSY`).
        let script = format!("#!/bin/sh\n[ \"$1 $2\" = \"which zig\" ] && echo {}\n", zig.display());
        let wrote = Command::new("/bin/sh").args(["-c", "printf '%s' \"$1\" > \"$2\" && chmod 755 \"$2\"", "_", &script]).arg(&mise).status();
        assert!(wrote.unwrap().success());
        std::os::unix::fs::symlink(&mise, &shim).unwrap();
        assert_eq!(behind_mise_shim(&shim), Some(zig.clone()));
        assert_eq!(behind_mise_shim(&zig), None);
        assert_eq!(behind_mise_shim(&mise), None);
        fs::remove_dir_all(dir).unwrap();
    }
}
