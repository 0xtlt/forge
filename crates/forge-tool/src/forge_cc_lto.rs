//! The link of `forge cc -flto` and `forge c++ -flto`: the objects Forge
//! compiled, optimized again as one program. Nothing of it needs rustc.
//!
//! An object of `forge cc` is an ordinary one, with the module it was compiled
//! from next to its native code. So the link without `-flto` always works,
//! and that is where this one starts: it asks the linker.
//!
//! 1. The driver of the compiler says the command of the linker (`-###`).
//!    [`Options::read`] knows what each of its options means for the symbols of
//!    the program. An option it does not know ends the attempt.
//! 2. The linker links the objects as they are, into the scratch directory, and
//!    says which objects and which members of archives it loads, in order. That
//!    is the program: the order of the inputs, the search for libraries and the
//!    rules of archives are the linker's.
//! 3. [`program::link`] merges all connected inputs. Only proven closed
//!    components can have separate objects ([`partitions`]). The symbols
//!    of the others, and those the linked program exports, say what stays
//!    visible.
//! 4. The optimized code takes the place of the first object it stands
//!    for, the other ones leave the command, and the linker runs again. It must
//!    load the same objects, with the new one in the place of those whose code
//!    it has, run their constructors in the same order, export the same
//!    symbols and use the same shared libraries.
//!
//! Whatever goes wrong before that, the objects are linked as they are
//! ([`Outcome::Native`]), and the errors are those of that link. LLVM bitcode
//! among the inputs is for the compiler's own link-time optimization, which
//! takes Forge's objects as native ones ([`Outcome::Compiler`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Output as Ran, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use forge::ir::body_cache::{BodyCacheStats, with_body_cache_opts};
use forge::ir::c_payload::{self, Frames};
use forge::{FramePointers, ir};
use forge_lto::program::{self, Input, Symbols, Visible};
use forge_lto::symbols::{canonical_name, read_member};
use object::read::archive::ArchiveFile;
use object::read::elf::Dyn as _;
use object::read::macho::{FatArch as _, MachHeader as _};
use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

use super::driver::{self, Launch};
use super::{Lang, guarded, link_plan, options, salt, timeout, write_object};
use crate::hash::Hasher;
use crate::hub::link::{Body, Edge, Participation};
use crate::hub::rust_lto::{Admitted, Artifact};
use crate::store::{self, HashedBytes, Manifest, Output, Store};

#[path = "forge_cc_lto_partitions.rs"]
mod partitions;
#[path = "forge_cc_lto_swift.rs"]
mod swift;

/// What became of a link with `-flto`.
pub(super) enum Outcome {
    /// The program is linked. `debug`: from an object with debug information
    /// that goes with the scratch directory.
    Linked { debug: bool },
    /// The objects are to be linked as they are, and why.
    Native(String),
    /// The compiler's command, with its own `-flto`, and why.
    Compiler(String),
}

/// What ends the attempt.
enum Stop {
    Native(String),
    Compiler(String),
}

impl From<String> for Stop {
    fn from(why: String) -> Stop {
        Stop::Native(why)
    }
}

impl From<&str> for Stop {
    fn from(why: &str) -> Stop {
        Stop::Native(why.into())
    }
}

/// Links `args`, a command of objects alone, whose `-flto` is Forge's. `store`
/// is the root of the object cache.
pub(super) fn link(launch: &Launch<'_>, store: &Path, args: &[String], output: &str, scratch: &Path) -> Outcome {
    match attempt(launch, store, args, output, scratch, None) {
        Ok(debug) => Outcome::Linked { debug },
        Err(Stop::Native(why)) => Outcome::Native(why),
        Err(Stop::Compiler(why)) => Outcome::Compiler(why),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct HubLink<'a> {
    /// Published product, independent of the private output of this link.
    pub(crate) product: &'a Path,
    pub(crate) target: &'a forge_iface::Target,
    pub(crate) exports: &'a BTreeSet<String>,
    pub(crate) sites: &'a [String],
    pub(crate) bodies: &'a [Body],
    pub(crate) result: &'a std::cell::OnceCell<Participation>,
    pub(crate) index: Option<&'a Artifact>,
    pub(crate) required: bool,
}

pub(super) fn hub_link(launch: &Launch<'_>, root: &Path, args: &[String], output: &str, scratch: &Path,
    plan: HubLink<'_>) -> Result<(), String> {
    attempt(launch, root, args, output, scratch, Some(plan)).map(|_| ()).map_err(|why| match why {
        Stop::Native(reason) | Stop::Compiler(reason) => reason,
    })
}

fn select_members(objects: &mut [Object], plan: HubLink<'_>, native: &[String]) -> Result<BTreeMap<usize, Admitted>, String> {
    let HubLink { index, required, .. } = plan;
    // An embedded payload in a Hub runtime or allocator archive never
    // grants admission. Only the explicit index can supply archive bodies.
    for o in objects.iter_mut().filter(|o| o.archive.is_some()) {
        o.ours = false;
    }
    // Check direct inputs on every path, before consulting a link cache.
    for o in objects.iter_mut() {
        let Some(at) = o.argument else { continue };
        let path = Path::new(&native[at]);
        let body = plan.bodies.iter().find(|b| b.path == path).ok_or("unknown Hub object")?;
        // Objective-C IR can supply a leaf to a caller, but its original
        // object must own the metadata in both links. Never merge it.
        o.ours = body.ir && !body.objc();
        if body.digest != blake3::hash(&o.bytes).to_hex().as_str() {
            return Err(format!("{} changed before LTO", o.name));
        }
    }
    // The native linker's map/trace decides extraction.
    let mut rust = BTreeMap::new();
    if let Some(index) = index {
        let mut admitted = index.load(required).map_err(|e| e.to_string())?;
        for (i, o) in objects.iter_mut().enumerate().filter(|(_, o)| o.archive.as_ref() == Some(&index.archive)) {
            let Some(unit) = o.loaded.member.as_ref().and_then(|name| admitted.remove(name)) else { continue };
            if crate::hash::hex_of(&o.bytes) != unit.object {
                return Err(format!("{} changed since Rust index validation", o.name));
            }
            // The index validated rustc's own ELF STT_FILE marker and
            // rejected any other source merged into this exact member.
            o.symbols.foreign = false;
            rust.insert(i, unit);
        }
        if required && let Some((name, _)) = admitted.first_key_value() {
            return Err(format!("required Rust member {name} was not loaded"));
        }
    }
    if index.is_some() && rust.is_empty() && objects.iter().filter(|o| o.ours && forge::read_ir_payload(&o.bytes).is_some()).count() < 2 {
        return Err("no eligible Rust member and fewer than two other modules".into());
    }
    Ok(rust)
}

fn attempt(launch: &Launch<'_>, root: &Path, args: &[String], output: &str, scratch: &Path, plan: Option<HubLink<'_>>) -> Result<bool, Stop> {
    let hub = plan.is_some();
    let index = plan.as_ref().and_then(|p| p.index);
    let started = Instant::now();
    let native = driver::without_lto(args);
    let arguments = driver::inputs(&native);
    let darwin = driver::links_for_darwin(&native);
    let First { options, program, loaded, replay } = first_link(launch, &native, &arguments, scratch)?;
    let objects = Objects::read(&loaded, &arguments, &native)?;
    if let Some((name, what)) = objects.bitcode {
        return Err(Stop::Compiler(format!("{name} is {what}")));
    }
    let mut objects = objects.found;
    let rust = if let Some(plan) = plan { select_members(&mut objects, plan, &native)? } else { BTreeMap::new() };
    let dependencies = options.depfile.as_ref().map(|file| fs::read(file).map_err(|e| format!("{}: {e}", file.display()))).transpose()?;

    let mut target = Target::of(objects.iter().filter(|o| o.ours), darwin)?;
    for (i, unit) in &rust {
        target.check_rust(&objects[*i], unit, darwin)?;
        // The admitted profile requires unwind tables and a frame chain for
        // non-leaf functions, including calls left across a native boundary.
        target.unwind = true;
        target.frames = Frames::NonLeaf;
    }
    if hub {
        let host = crate::wrapper::HOST_TARGET;
        let matches = match host {
            "aarch64-apple-darwin" => target.triple.starts_with("arm64-apple-macosx"),
            "x86_64-apple-darwin" => target.triple.starts_with("x86_64-apple-macosx"),
            _ => target.triple == host,
        };
        if !matches { return Err(format!("Hub target {host} differs from {}", target.triple).into()); }
    }
    // (What the linker looks for without an option: `-e`, `-init` and `-fini`.)
    let names = ["main", "_start", "_init", "_fini"].map(str::to_string).into_iter().collect();
    let mut visible = Visible { names, exported: options.exported, united: darwin };
    visible.names.extend(options.names.iter().cloned());
    if let Some(plan) = plan {
        // Keep external C-linkage probes (including Zig exports) observable
        // through internalization. This never introduces a call or definition.
        for site in plan.sites {
            if let Some((caller, _)) = site.split_once('=') && let Some((_, name)) = caller.split_once('.') {
                visible.names.insert(name.to_owned());
            }
        }
    }
    // A native callback can reference any exported Rust symbol. Keep
    // them available even if all the calls from the merged IR disappear.
    for &i in rust.keys() {
        visible.names.extend(objects[i].symbols.defined().cloned());
    }
    if let Some(plan) = plan && darwin
        && let Some(inputs) = swift::Inputs::new(plan, &objects, &native, !rust.is_empty())?
    {
        let first = First { options, program, loaded, replay };
        let store = Store::new(root).without_exdev_note();
        inputs.link(launch, &store, Path::new(output), scratch, &first, &visible)?;
        return Ok(false);
    }
    let linked = Dynamic::read(&program, index.is_some())?;
    visible.names.extend(linked.exports.iter().cloned());
    // Hub may compare a retained caller with the reference image before
    // publishing. Its private scratch directory owns both links.
    if !hub { let _ = fs::remove_file(&program); }

    let store = Store::new(root).without_exdev_note();
    let settings = link_settings(&target, &visible).ok_or("this forge cannot identify itself")?;
    let indexed: Vec<_> = rust.keys().copied().collect();
    let cache = LinkCache { store: &store, settings: &settings, output, scratch, plan };
    // Indexed Rust and Swift ownership have separate admission contracts.
    let split = if index.is_none() { cache.partitions(&objects, &target, &visible)? } else { None };
    let optimized = match split {
        Some(parts) => parts,
        None => cache.whole(launch, &objects, target, visible, rust, started)?,
    };
    let Optimized { report, replacements, .. } = &optimized;
    go_on()?;
    if hub && let Some((i, why)) = report.left.iter().find(|(i, _)| objects[*i].argument.is_some()) {
        return Err(format!("{} cannot be fused: {why}", objects[*i].name).into());
    }
    for i in indexed {
        if !report.merged.contains(&i) {
            let why = report.left.iter().find(|(j, _)| *j == i).map_or("missing from fusion", |(_, s)| s.as_str());
            return Err(format!("{} cannot be fused: {why}", objects[i].name).into());
        }
        launch.say(&format!("link-time optimization: indexed Rust member {}", objects[i].name));
    }
    let optimization_time = started.elapsed();

    // The place of the first input whose code is in the new object: nothing
    // before it can need that code from an archive, and what comes after finds
    // it defined. (Whether constructors run in their order from there,
    // [`check_loaded`] says.)
    let mut link = Vec::with_capacity(native.len() + 1);
    let gone: HashSet<usize> = report.merged.iter().filter_map(|&i| objects[i].argument).collect();
    let archives: HashSet<&Path> = report.merged.iter().filter_map(|&i| objects[i].archive.as_deref()).collect();
    let given: Vec<(usize, PathBuf)> = arguments.iter().filter_map(|&at| Some((at, fs::canonicalize(&native[at]).ok()?))).collect();
    let mut places: Vec<usize> = gone.iter().copied().collect();
    for archive in archives {
        // One the command names, or one of its `-l`.
        let is_library = |a: &String| a.starts_with("-l") || a == "-Xlinker" || a.starts_with("-Wl,") && a.contains(",-l");
        places.extend(given.iter().find(|(_, path)| path == archive).map(|(at, _)| *at).or_else(|| native.iter().position(is_library)));
    }
    let first = places.into_iter().min().ok_or("no place for the object")?;
    for (at, arg) in native.iter().enumerate() {
        if at == first {
            for (path, _) in replacements { link.push(text(path)?); }
        }
        if !gone.contains(&at) {
            link.push(arg.clone());
        }
    }
    let list = LoadList { darwin, map: options.map.clone().unwrap_or_else(|| scratch.join("final.map")), scratch };
    let out = list.optimized(launch, &link, options.map.is_none(), replay)?;
    go_on()?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr);
        let first = said.lines().find(|l| l.contains("error") || l.contains("undefined") || l.contains("duplicate")).unwrap_or_default();
        return Err(format!("the linker refuses the optimized object {}", first.trim()).into());
    }
    check_loaded(&list.read(&out)?, &loaded, &objects, &report.merged, replacements)?;
    let final_image = Dynamic::read(Path::new(output), index.is_some())?;
    check_dynamic(&final_image, &linked, &objects)?;
    if index.is_some() && final_image.exports != linked.exports {
        return Err("the indexed Rust link changed the image exports".into());
    }
    if hub && (final_image.metadata != linked.metadata || final_image.image_info != linked.image_info) {
        return Err("Swift or Objective-C image metadata changed".into());
    }
    if hub && final_image.libraries != linked.libraries {
        return Err("the ordered dynamic dependencies changed".into());
    }
    if let (Some(file), Some(before)) = (&options.depfile, dependencies) {
        rewrite_dependencies(file, &before)?;
    }
    use std::io::Write as _;
    let _ = std::io::stderr().write_all(&out.stderr);
    if launch.explaining() {
        explain(launch, &objects, &optimized, optimization_time.as_millis());
    }
    if let Some(plan) = plan {
        let mut result = Participation::default();
        for &i in &report.merged {
            let o = &objects[i];
            let Some(path) = o.argument.map(|at| PathBuf::from(&native[at])).or_else(|| o.archive.clone()) else { continue };
            if !plan.sites.is_empty() {
                // A retained Swift probe may have local linkage. Include
                // only the archive members which actually participated.
                let file = object::File::parse(&*o.bytes).map_err(|e| e.to_string())?;
                let names = file.symbols().filter(|s| s.is_definition() && s.kind() == object::SymbolKind::Text)
                    .filter_map(|s| s.name().ok()).map(|n| canonical_name(n, darwin));
                result.definitions.entry(path.clone()).or_default().extend(names);
            }
            result.merged.insert(path);
        }
        if darwin {
            result.edges = swift::merged_edges(plan, &objects, &native, &report.merged);
        }
        let _ = plan.result.set(result);
    }
    Ok(report.debug)
}

/// The link of the objects as they are.
struct First {
    replay: bool,
    options: Options,
    program: PathBuf,
    /// What is in it.
    loaded: Vec<Loaded>,
}

fn first_link(launch: &Launch<'_>, native: &[String], arguments: &[usize], scratch: &Path) -> Result<First, Stop> {
    let darwin = driver::links_for_darwin(native);
    // Resolve the actual reference invocation, including its private map.
    // The inspection below and the executable command must agree.
    let program = scratch.join("native");
    let list = LoadList { darwin, map: scratch.join("native.map"), scratch };
    let reference = list.traced(&driver::with_output(native, &text(&program)?))?;
    let probe = link_plan::prepare(launch, &reference, link_plan::Phase::Reference);
    let command = match &probe {
        Some(plan) => Ok(plan.argv.clone()),
        None => linker_command(launch, native, scratch),
    };
    let run = || -> Result<First, Stop> {
        let mut options = inspect(native, arguments, &command)?;
        // The generated map belongs to the reference, not the user's final link.
        if probe.is_some() {
            options.map = None;
        }
        let out = list.run(launch, &reference, probe.as_ref())?;
        go_on()?;
        if !out.status.success() {
            return Err("the objects do not link as they are".into());
        }
        Ok(First { options, program, loaded: list.read(&out)?, replay: probe.is_some() })
    };
    run().map_err(|stop| match stop {
        // (What a linker makes of LLVM bitcode, not all of them say.)
        Stop::Native(why) if !driver::ended() => {
            bitcode(native, command.as_deref().unwrap_or_default()).map_or(Stop::Native(why), Stop::Compiler)
        }
        stop => stop,
    })
}

fn inspect(native: &[String], arguments: &[usize], command: &Result<Vec<String>, String>) -> Result<Options, Stop> {
    let mut with_ir = false;
    for &at in arguments {
        // (The linker says what is wrong with a file that is not there.)
        let Ok(bytes) = fs::read(&native[at]) else { continue };
        match kind(&bytes) {
            Kind::Bitcode(what) => return Err(Stop::Compiler(format!("{} is {what}", native[at]))),
            Kind::Text(text) => check_script(&native[at], &text)?,
            _ => with_ir |= memchr::memmem::find(&bytes, &c_payload::MAGIC_PREFIX).is_some(),
        }
    }
    if !with_ir {
        return Err("no object has Forge's IR".into());
    }
    let darwin = driver::links_for_darwin(native);
    Ok(Options::read(&command.as_ref().map_err(String::clone)?[1..], darwin)?)
}

/// Nothing starts once a signal ended the command.
fn go_on() -> Result<(), String> {
    if driver::ended() { Err("interrupted".into()) } else { Ok(()) }
}

fn text(path: &Path) -> Result<String, String> {
    path.to_str().map(str::to_string).ok_or_else(|| format!("{}: a name that is not text", path.display()))
}

fn explain(launch: &Launch<'_>, objects: &[Object], optimized: &Optimized, ms: u128) {
    let report = &optimized.report;
    let (hits, parts) = (optimized.hits, optimized.replacements.len());
    let n = report.merged.len();
    let what = if parts == 1 {
        "as one".to_string()
    } else {
        format!("in {parts} closed partitions ({hits} from the cache), {} functions restored", optimized.restored)
    };
    let how = if hits == parts { "from the cache" } else { "optimized by Forge" };
    launch.say(&format!(
        "link-time optimization: {n} object{} {what}, {how} in {ms} ms: {} functions, {} symbols of the program's own",
        if n == 1 { "" } else { "s" },
        report.functions,
        report.internalized,
    ));
    for (i, why) in &report.left {
        launch.say(&format!("link-time optimization: {} stays a native object: {why}", objects[*i].name));
    }
    let merged: HashSet<usize> = report.merged.iter().copied().chain(report.left.iter().map(|(i, _)| *i)).collect();
    for (_, o) in objects.iter().enumerate().filter(|(i, o)| !merged.contains(i) && o.argument.is_some()) {
        let why = if forge::read_ir_payload(&o.bytes).is_some() { "IR excluded from fusion" } else { "it has no Forge IR" };
        launch.say(&format!("link-time optimization: {} stays a native object: {why}", o.name));
    }
}

// ------------------------------------------------------------------- files

enum Kind {
    Object,
    Archive,
    /// For the compiler's own link-time optimization, and what it is.
    Bitcode(&'static str),
    /// A shared library, or the list of the symbols of one.
    Shared,
    /// A script of the linker.
    Text(String),
    Other,
}

const LLVM_BITCODE: &str = "LLVM bitcode";

fn kind(bytes: &[u8]) -> Kind {
    let half = |at: usize| bytes.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    if bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"!<thin>\n") {
        return Kind::Archive;
    }
    if bytes.starts_with(b"BC\xc0\xde") || bytes.starts_with(b"\xde\xc0\x17\x0b") {
        return Kind::Bitcode(LLVM_BITCODE);
    }
    if bytes.starts_with(b"\x7fELF") {
        return match half(16) {
            Some(1) if is_slim(bytes) => Kind::Bitcode("GCC's IR alone"),
            Some(1) => Kind::Object,
            Some(3) => Kind::Shared,
            _ => Kind::Other,
        };
    }
    if bytes.starts_with(b"\xcf\xfa\xed\xfe") {
        return match half(12) {
            Some(1) => Kind::Object,
            Some(6 | 9) => Kind::Shared,
            _ => Kind::Other,
        };
    }
    match std::str::from_utf8(bytes) {
        Ok(text) if text.starts_with("--- !tapi") || text.starts_with('{') => Kind::Shared,
        Ok(text) if !text.contains('\0') => Kind::Text(text.to_string()),
        _ => Kind::Other,
    }
}

/// An object of `gcc -flto` without native code.
fn is_slim(bytes: &[u8]) -> bool {
    let Ok(file) = object::File::parse(bytes) else { return false };
    file.symbols().any(|s| s.name() == Ok("__gnu_lto_slim"))
}

/// The part for `cpu` of a Mach-O file for several processors, or the file.
fn thin(bytes: &[u8], cpu: Option<u32>) -> &[u8] {
    let Some(cpu) = cpu else { return bytes };
    let slice = |arches: &[object::macho::FatArch32]| arches.iter().find(|a| a.cputype() == cpu).and_then(|a| a.data(bytes).ok());
    match object::read::macho::MachOFatFile32::parse(bytes) {
        Ok(fat) => slice(fat.arches()).unwrap_or(bytes),
        Err(_) => bytes,
    }
}

/// The processor of a Mach-O object.
fn cpu(bytes: &[u8]) -> Option<u32> {
    let header = object::macho::MachHeader64::<object::Endianness>::parse(bytes, 0).ok()?;
    let endian = header.endian().ok()?;
    Some(header.cputype(endian))
}

/// What among the files of a link is for the compiler's own link-time
/// optimization, needed or not: those that `native` and `command` (the
/// linker's) name, and the static libraries the linker looks for.
fn bitcode(native: &[String], command: &[String]) -> Option<String> {
    let named = [native, command].into_iter().flat_map(|args| {
        let output = |i: usize| i > 0 && matches!(args[i - 1].as_str(), "-o" | "--output");
        args.iter().enumerate().filter(move |(i, _)| !output(*i)).map(|(_, a)| PathBuf::from(a))
    });
    let mut seen = HashSet::new();
    named.chain(static_libraries(command)).filter(|file| seen.insert(file.clone())).find_map(|file| {
        use std::io::Read as _;
        // (The linker's command also names files as large as `libLTO`.)
        let mut head = [0; 20];
        fs::File::open(&file).ok()?.read_exact(&mut head).ok()?;
        if !matches!(kind(&head), Kind::Archive | Kind::Bitcode(_) | Kind::Object) {
            return None;
        }
        let bytes = fs::read(&file).ok()?;
        match kind(&bytes) {
            Kind::Bitcode(what) => Some(format!("{} is {what}", file.display())),
            Kind::Archive if has_bitcode(&file, &bytes) => Some(format!("{} has LLVM bitcode", file.display())),
            _ => None,
        }
    })
}

fn has_bitcode(archive: &Path, bytes: &[u8]) -> bool {
    let Ok(file) = ArchiveFile::parse(bytes) else { return false };
    let dir = archive.parent().unwrap_or(Path::new(""));
    let is_thin = file.is_thin();
    file.members().flatten().any(|m| {
        let name = String::from_utf8_lossy(m.name());
        let object = if is_thin { fs::read(dir.join(&*name)).ok() } else { m.data(bytes).ok().map(<[u8]>::to_vec) };
        object.is_some_and(|o| matches!(kind(&o), Kind::Bitcode(_)))
    })
}

/// The static libraries among those that a command of the linker looks for.
fn static_libraries(command: &[String]) -> Vec<PathBuf> {
    let value = |names: [&str; 3]| {
        let mut found = Vec::new();
        let mut args = command.iter();
        while let Some(arg) = args.next() {
            match names.iter().find_map(|n| arg.strip_prefix(n)) {
                Some("") => found.extend(args.next().map(String::as_str)),
                Some(value) => found.push(value),
                None => {}
            }
        }
        found
    };
    let (dirs, names) = (value(["--library-path=", "--library-path", "-L"]), value(["--library=", "--library", "-l"]));
    let shared = !command.iter().any(|a| matches!(a.as_str(), "-static" | "--static" | "-Bstatic" | "-dn" | "-non_shared"));
    let find = |name: &&str| {
        let files = match name.strip_prefix(':') {
            Some(file) => vec![file.to_string()],
            None => ["so", "tbd", "dylib"].iter().filter(|_| shared).chain(&["a"]).map(|ext| format!("lib{name}.{ext}")).collect(),
        };
        dirs.iter().flat_map(|dir| files.iter().map(move |f| Path::new(dir).join(f))).find(|f| f.is_file())
    };
    names.iter().filter_map(find).filter(|f| f.extension().is_none_or(|e| e == "a")).collect()
}

/// A script that only names libraries, as `libc.so` is one, says nothing this
/// step has to know: the linker lists what it loads.
fn check_script(name: &str, script: &str) -> Result<(), String> {
    let mut plain = String::new();
    let mut rest = script;
    while let Some((before, comment)) = rest.split_once("/*") {
        plain.push_str(before);
        plain.push(' ');
        rest = comment.split_once("*/").map_or("", |(_, after)| after);
    }
    plain.push_str(rest);
    let commands = ["INPUT", "GROUP", "AS_NEEDED", "OUTPUT_FORMAT"];
    let mut depth = 0;
    for word in plain.replace('(', " ( ").replace(')', " ) ").split_whitespace() {
        match word {
            "(" => depth += 1,
            ")" => depth -= 1,
            _ if depth > 0 || commands.contains(&word) => {}
            _ => return Err(format!("{name} is a linker script")),
        }
    }
    Ok(())
}

// --------------------------------------------------------- the linker's command

/// The command the driver of the compiler runs for a link of objects: the
/// linker, and its arguments.
fn linker_command(launch: &Launch<'_>, native: &[String], scratch: &Path) -> Result<Vec<String>, String> {
    let unknown = || "the compiler does not say the linker's command".to_string();
    let out = launch.linking(native, scratch).arg("-###").env("LC_ALL", "C").stdin(Stdio::null()).output().map_err(|_| unknown())?;
    let said = String::from_utf8(out.stderr).map_err(|_| unknown())?;
    let mut commands = said.lines().filter(|l| l.starts_with(' ')).filter_map(words).filter(|w| w.iter().any(|w| w == "-o"));
    match (commands.next(), commands.next()) {
        (Some(command), None) => Ok(command),
        _ => Err(unknown()),
    }
}

/// The arguments of a line of `-###`, of Clang, which quotes each of them, or
/// of gcc, which only quotes those with other characters than those of a name.
fn words(line: &str) -> Option<Vec<String>> {
    let (mut words, mut word) = (Vec::new(), None::<String>);
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            ' ' => words.extend(word.take()),
            '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next()? {
                        '"' => break,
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

/// What the options of the linker say about the symbols of the program.
#[derive(Debug, Default, PartialEq, Eq)]
struct Options {
    /// The output exports the symbols of default visibility: it is a shared
    /// library, or it is asked to.
    exported: bool,
    /// Symbols the command names.
    names: Vec<String>,
    /// `--dependency-file`.
    depfile: Option<PathBuf>,
    /// `-map` of the linker of macOS, of which there is only one.
    map: Option<PathBuf>,
}

/// What an option is to [`Options::read`], and how many arguments follow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Meaning {
    /// Nothing to the symbols of the program.
    Nothing(usize),
    /// [`Options::exported`]
    Exports(usize),
    /// The next argument, or what is after `=`, is a symbol.
    Symbol,
    Depfile,
    Map,
}

/// `-O2`: how much the linker does for the size of its own tables.
fn is_level(arg: &str) -> bool {
    matches!(arg, "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Oz")
}

/// The options of Apple's linker. Those that load objects nothing needs, that
/// give a symbol another name, or that this list does not have, are for a link
/// of the objects as they are.
pub(super) fn darwin_option(arg: &str) -> Option<Meaning> {
    use Meaning::*;
    Some(match arg {
        "-demangle" | "-dynamic" | "-execute" | "-no_deduplicate" | "-deduplicate" | "-dead_strip" | "-dead_strip_dylibs"
        | "-headerpad_max_install_names" | "-search_paths_first" | "-search_dylibs_first" | "-S" | "-x" | "-X" | "-s" | "-pie" | "-no_pie"
        | "-bind_at_load" | "-adhoc_codesign" | "-no_adhoc_codesign" | "-no_uuid" | "-w" | "-fatal_warnings" | "-ld_classic" | "-ld_new"
        | "-twolevel_namespace" | "-no_exported_symbols" | "-no_function_starts" | "-function_starts" | "-no_data_in_code_info"
        | "-data_in_code_info" | "-mark_dead_strippable_dylib" | "-application_extension" | "-no_application_extension"
        | "-no_warn_duplicate_libraries" | "-warn_duplicate_libraries" | "-no_fixup_chains" | "-fixup_chains" | "-reproducible"
        | "-no_warn_inits" | "-no_weak_imports" => Nothing(0),
        "-arch" | "-syslibroot" | "-o" | "-lto_library" | "-mllvm" | "-framework" | "-weak_framework" | "-needed_framework" | "-rpath"
        | "-install_name" | "-dylib_install_name" | "-current_version" | "-dylib_current_version" | "-compatibility_version"
        | "-dylib_compatibility_version" | "-headerpad" | "-stack_size" | "-pagezero_size" | "-undefined" | "-U" | "-macosx_version_min"
        | "-macos_version_min" | "-needed_library" | "-weak_library" | "-object_path_lto" | "-dyld_env" => Nothing(1),
        "-platform_version" | "-sectcreate" => Nothing(3),
        "-dylib" | "-bundle" | "-export_dynamic" | "-flat_namespace" => Exports(0),
        "-exported_symbols_list" | "-exported_symbol" | "-unexported_symbols_list" | "-unexported_symbol" => Exports(1),
        "-u" | "-e" | "-init" => Symbol,
        "-map" => Map,
        _ if is_level(arg) => Nothing(0),
        // (Not `-lazy_library` and the like, nor `-ObjC` above.)
        _ if !arg.starts_with("-lazy") && ["-L", "-F", "-l", "-weak-l", "-needed-l"].iter().any(|p| arg.starts_with(p)) => Nothing(0),
        _ => return None,
    })
}

/// The same for GNU ld, gold, lld and mold. `arg` is without its value, and
/// starts with one `-`. Not the options that say something of the archives the
/// merged objects are from (`--exclude-libs`), or of their place in the command
/// (`--start-lib`): the new object has another one.
fn elf_option(arg: &str, value: Option<&str>) -> Option<Meaning> {
    use Meaning::*;
    // (An option and its value: in one argument with `=`, or in two.)
    let separate = usize::from(value.is_none());
    Some(match arg {
        "-EL" | "-EB" | "-X" | "-x" | "-s" | "-S" | "-strip-all" | "-strip-debug" | "-discard-all" | "-discard-locals" | "-pie"
        | "-pic-executable" | "-no-pie" | "-static" | "-static-pie" | "-no-dynamic-linker" | "-Bstatic" | "-Bdynamic" | "-dn" | "-dy"
        | "-non_shared" | "-call_shared" | "-nostdlib" | "-build-id" | "-eh-frame-hdr" | "-no-eh-frame-hdr" | "-ld-generated-unwind-info"
        | "-no-ld-generated-unwind-info" | "-as-needed" | "-no-as-needed" | "-push-state" | "-pop-state" | "-start-group" | "-end-group"
        | "-(" | "-)" | "-gc-sections" | "-no-gc-sections" | "-icf" | "-no-undefined" | "-allow-shlib-undefined"
        | "-no-allow-shlib-undefined" | "-copy-dt-needed-entries" | "-no-copy-dt-needed-entries" | "-enable-new-dtags"
        | "-disable-new-dtags" | "-fatal-warnings" | "-no-fatal-warnings" | "-no-warnings" | "-warn-common" | "-no-warn-mismatch"
        | "-no-warn-rwx-segments" | "-warn-rwx-segments" | "-no-warn-execstack" | "-warn-execstack" | "-relax" | "-no-relax" | "-Bsymbolic"
        | "-Bsymbolic-functions" | "-Bsymbolic-non-weak-functions" | "-emit-relocs" | "-q" | "-threads" | "-no-threads"
        | "-sort-common" | "-demangle" | "-no-demangle" | "-color-diagnostics" | "-gdb-index" | "-no-gdb-index" | "-no-rosegment"
        | "-rosegment" | "-fix-cortex-a53-843419" | "-no-fix-cortex-a53-843419" | "-fix-cortex-a53-835769" | "-no-fix-cortex-a53-835769"
        | "-omagic" | "-no-omagic" | "-nmagic" | "-no-nmagic" | "-N" | "-n" | "-g" | "-be8" | "-no-apply-dynamic-relocs"
        | "-apply-dynamic-relocs" | "-strip-unneeded" | "-dc" | "-dp" | "-d" | "-no-export-dynamic" | "-no-keep-memory" | "-reduce-memory-overheads" => Nothing(0),
        "-o" | "-output" | "-m" | "-dynamic-linker" | "-I" | "-plugin" | "-plugin-opt" | "-L" | "-library-path" | "-l" | "-library"
        | "-rpath" | "-R" | "-rpath-link" | "-soname" | "-h" | "-sysroot" | "-hash-style" | "-Map" | "-unresolved-symbols"
        | "-sort-section" | "-compress-debug-sections" | "-thread-count" | "-pack-dyn-relocs" | "-package-metadata" | "-mllvm" | "-image-base"
        | "-Ttext-segment" | "-max-page-size" | "-strip-debug-non-line" | "-f" | "-auxiliary" | "-F" | "-filter" | "-spare-dynamic-tags" => {
            Nothing(separate)
        }
        "-z" => Nothing(separate),
        "-shared" | "-Bshareable" | "-export-dynamic" | "-E" => Exports(0),
        "-version-script" | "-dynamic-list" | "-export-dynamic-symbol" | "-export-dynamic-symbol-list" => Exports(separate),
        "-u" | "-undefined" | "-require-defined" | "-e" | "-entry" | "-init" | "-fini" => Symbol,
        "-dependency-file" => Depfile,
        _ if is_level(arg) => Nothing(0),
        _ => return None,
    })
}

/// The options of one letter whose value can follow in the same argument.
const JOINED: &[&str] = &["-L", "-l", "-z", "-m", "-u"];

/// An option of GNU ld: its name with one dash, what it means, and the value
/// that is in the same argument.
fn read_elf(arg: &str) -> Option<(String, Meaning, Option<&str>)> {
    let one_dash = |name: &str| if name.starts_with("--") { name[1..].to_string() } else { name.to_string() };
    if let Some((name, value)) = arg.split_once('=') {
        let name = one_dash(name);
        if let Some(meaning) = elf_option(&name, Some(value)) {
            return Some((name, meaning, Some(value)));
        }
    }
    let name = one_dash(arg);
    if let Some(meaning) = elf_option(&name, None) {
        return Some((name, meaning, None));
    }
    // `-maarch64linux`, `-lm`, `-L/usr/lib`, `-O2`.
    let short = JOINED.iter().find(|short| arg.starts_with(**short))?;
    let value = Some(&arg[short.len()..]);
    Some((short.to_string(), elf_option(short, value)?, value))
}

impl Options {
    /// Those of a command of the linker. An option this does not know could
    /// change which symbols the program has.
    fn read(args: &[String], darwin: bool) -> Result<Options, String> {
        let mut options = Options::default();
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            if !arg.starts_with('-') || arg == "-" {
                if arg.starts_with('@') {
                    return Err("the linker's command is in a file".into());
                }
                continue;
            }
            let unknown = || format!("the linker's option `{arg}` is not one that link-time optimization knows");
            let known = if darwin { darwin_option(arg).map(|meaning| (arg.to_string(), meaning, None)) } else { read_elf(arg) };
            let (name, meaning, value) = known.ok_or_else(unknown)?;
            let mut next = || value.or_else(|| args.next()).map(str::to_string).ok_or_else(unknown);
            match meaning {
                Meaning::Nothing(n) | Meaning::Exports(n) => {
                    options.exported |= matches!(meaning, Meaning::Exports(_));
                    let values: Vec<&str> = (0..n).filter_map(|_| args.next()).collect();
                    let value = value.or(values.first().copied()).unwrap_or_default();
                    if (name.as_str(), value) == ("-z", "muldefs") {
                        return Err(format!("the linker's option `-z {value}` takes several definitions of a symbol"));
                    }
                }
                Meaning::Symbol => options.names.push(canonical_name(&next()?, darwin)),
                Meaning::Depfile => options.depfile = Some(next()?.into()),
                Meaning::Map => options.map = Some(next()?.into()),
            }
        }
        Ok(options)
    }
}

// ------------------------------------------------------- what the linker loads

/// A file the linker loads, or one member of an archive.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Loaded {
    path: PathBuf,
    member: Option<String>,
}

impl fmt::Display for Loaded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.member {
            Some(member) => write!(f, "{}({member})", self.path.display()),
            None => write!(f, "{}", self.path.display()),
        }
    }
}

/// How a linker says what it loads.
struct LoadList<'a> {
    darwin: bool,
    /// The file where Apple's linker writes it.
    map: PathBuf,
    scratch: &'a Path,
}

impl LoadList<'_> {
    fn traced(&self, args: &[String]) -> Result<Vec<String>, String> {
        let mut args = args.to_vec();
        if self.darwin {
            let map = text(&self.map)?;
            args.extend(["-Xlinker", "-map", "-Xlinker", &map].map(str::to_string));
        } else {
            // (Once, GNU ld only lists the archives.)
            args.extend(["-Wl,--trace", "-Wl,--trace"].map(str::to_string));
        }
        Ok(args)
    }

    fn optimized(&self, launch: &Launch<'_>, args: &[String], trace: bool, replay: bool) -> Result<Ran, String> {
        let traced;
        let args = if trace {
            traced = self.traced(args)?;
            &traced
        } else {
            args
        };
        let plan = if replay { link_plan::prepare(launch, args, link_plan::Phase::Final) } else { None };
        self.run(launch, args, plan.as_ref())
    }

    fn run(&self, launch: &Launch<'_>, args: &[String], plan: Option<&link_plan::Plan>) -> Result<Ran, String> {
        go_on()?;
        if let Some(out) = plan.and_then(|plan| plan.run(launch)) {
            return Ok(out);
        }
        go_on()?;
        let out = launch.linking(args, self.scratch).stdin(Stdio::null()).output();
        out.map_err(|e| format!("cannot run {}: {e}", launch.compiler_path().display()))
    }

    fn read(&self, out: &Ran) -> Result<Vec<Loaded>, String> {
        let unknown = || "the linker does not say what it loads".to_string();
        let found = if self.darwin {
            let map = fs::read(&self.map).map_err(|_| unknown())?;
            parse_map(&String::from_utf8_lossy(&map))
        } else {
            parse_trace(std::str::from_utf8(&out.stdout).map_err(|_| unknown())?)
        };
        found.filter(|f| !f.is_empty()).ok_or_else(unknown)
    }
}

/// `dir/libx.a(member.o)`, or a file. Apple's linker can write the place of the
/// member before its name: `libx.a[3](member.o)`.
fn parse_loaded(name: &str) -> Option<Loaded> {
    let plain = |path: &str| Path::new(path).is_file().then(|| Loaded { path: path.into(), member: None });
    let member = name.strip_suffix(')').and_then(|rest| {
        rest.match_indices('(').find_map(|(at, _)| {
            let mut archive = &rest[..at];
            while !Path::new(archive).is_file() {
                let inner = archive.strip_suffix(']')?;
                archive = &inner[..inner.rfind('[')?];
            }
            Some(Loaded { path: archive.into(), member: Some(rest[at + 1..].to_string()) })
        })
    });
    member.or_else(|| plain(name))
}

/// The files under `# Object files:` of a map of Apple's linker.
fn parse_map(map: &str) -> Option<Vec<Loaded>> {
    let mut files = Vec::new();
    for line in map.lines().skip_while(|l| !l.starts_with("# Object files:")).skip(1) {
        if line.starts_with('#') {
            return Some(files);
        }
        let name = line.strip_prefix('[')?.split_once("] ")?.1;
        if name != "linker synthesized" {
            files.push(parse_loaded(name)?);
        }
    }
    None
}

/// What `--trace`, given twice, prints: GNU ld lists an archive before its
/// members, `(libx.a)member.o`. mold lists those it does not load as well, after
/// another word than the name of a file.
fn parse_trace(trace: &str) -> Option<Vec<Loaded>> {
    let mut files = Vec::new();
    for line in trace.lines() {
        let gnu = line.strip_prefix('(').and_then(|rest| {
            rest.match_indices(')').find_map(|(at, _)| {
                Path::new(&rest[..at]).is_file().then(|| Loaded { path: rest[..at].into(), member: Some(rest[at + 1..].to_string()) })
            })
        });
        files.push(gnu.or_else(|| parse_loaded(line))?);
    }
    Some(files)
}

/// An object of the program.
struct Object {
    name: String,
    loaded: Loaded,
    /// Its place in the command, if it has one of its own.
    argument: Option<usize>,
    /// The archive it is a member of, by its real path.
    archive: Option<PathBuf>,
    bytes: Vec<u8>,
    symbols: Symbols,
    /// It can leave the command: the linker only loads it from there.
    ours: bool,
}

#[derive(Default)]
struct Objects {
    found: Vec<Object>,
    bitcode: Option<(String, &'static str)>,
}

impl Objects {
    /// The objects among `loaded`, in order. `arguments`: the places of the
    /// inputs in the command.
    fn read(loaded: &[Loaded], arguments: &[usize], command: &[String]) -> Result<Objects, String> {
        let real = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
        let mut places: HashMap<PathBuf, Vec<usize>> = HashMap::new();
        for &at in arguments {
            places.entry(real(Path::new(&command[at]))).or_default().push(at);
        }
        let mut files: HashMap<&Path, Vec<u8>> = HashMap::new();
        for l in loaded {
            if !files.contains_key(l.path.as_path()) {
                files.insert(&l.path, fs::read(&l.path).map_err(|e| format!("{}: {e}", l.path.display()))?);
            }
        }
        let processor = files.values().find_map(|bytes| cpu(bytes));
        // GNU ld names the files of a thin archive as if the command did.
        let mut in_thin: HashMap<PathBuf, PathBuf> = HashMap::new();
        for (path, bytes) in &files {
            if bytes.starts_with(b"!<thin>\n")
                && let Ok(archive) = ArchiveFile::parse(bytes.as_slice())
            {
                let dir = path.parent().unwrap_or(Path::new(""));
                for member in archive.members().flatten() {
                    in_thin.insert(real(&dir.join(&*String::from_utf8_lossy(member.name()))), real(path));
                }
            }
        }
        let mut objects = Objects::default();
        let mut done: HashSet<(&Path, &str)> = HashSet::new();
        for l in loaded {
            let bytes = thin(&files[l.path.as_path()], processor);
            let Some(member) = &l.member else {
                match kind(bytes) {
                    Kind::Archive | Kind::Shared => continue,
                    Kind::Text(text) => {
                        check_script(&l.path.display().to_string(), &text)?;
                        continue;
                    }
                    _ => {}
                }
                let path = real(&l.path);
                let argument = places.get(&path).and_then(|at| if let [at] = at[..] { Some(at) } else { None });
                let archive = if argument.is_none() { in_thin.get(&path).cloned() } else { None };
                let ours = argument.is_some() || archive.is_some();
                objects.add(l.path.display().to_string(), l, argument, archive, bytes.to_vec(), ours)?;
                continue;
            };
            if !done.insert((&l.path, member)) {
                continue;
            }
            let archive = ArchiveFile::parse(bytes).map_err(|e| format!("{}: {e}", l.path.display()))?;
            let dir = l.path.parent().unwrap_or(Path::new(""));
            let mut named = Vec::new();
            for m in archive.members() {
                let m = m.map_err(|e| format!("{}: {e}", l.path.display()))?;
                let name = String::from_utf8_lossy(m.name());
                let file = Path::new(&*name).file_name().and_then(OsStr::to_str);
                if name != member.as_str() && !(archive.is_thin() && (file == Some(member) || dir.join(&*name) == Path::new(member))) {
                    continue;
                }
                named.push(if archive.is_thin() {
                    fs::read(dir.join(&*name)).map_err(|e| format!("{name}: {e}"))?
                } else {
                    m.data(bytes).map_err(|e| format!("{name}: {e}"))?.to_vec()
                });
            }
            // Not which of several members of one name is in the program.
            let [bytes] = <[Vec<u8>; 1]>::try_from(named).map_err(|named| {
                let many = if named.is_empty() { "no member" } else { "several members" };
                format!("{} has {many} {member}", l.path.display())
            })?;
            objects.add(format!("{}({member})", l.path.display()), l, None, Some(real(&l.path)), bytes, true)?;
        }
        Ok(objects)
    }

    fn add(&mut self, name: String, l: &Loaded, argument: Option<usize>, archive: Option<PathBuf>, bytes: Vec<u8>, ours: bool) -> Result<(), String> {
        if let Kind::Bitcode(what) = kind(&bytes) {
            self.bitcode.get_or_insert((name, what));
            return Ok(());
        }
        let symbols = Symbols::read(&bytes).ok_or_else(|| format!("{name} is not an object"))?;
        self.found.push(Object { name, loaded: l.clone(), argument, archive, bytes, symbols, ours });
        Ok(())
    }
}

/// What the dynamic linker reads in a program.
#[derive(Debug, Default, PartialEq)]
struct Dynamic {
    /// The symbols it exports, for the shared libraries it uses (on ELF).
    exports: Vec<String>,
    /// The shared libraries it loads.
    libraries: Vec<String>,
    metadata: Vec<(String, u64)>,
    image_info: Vec<u8>,
}

impl Dynamic {
    fn read(program: &Path, indexed: bool) -> Result<Dynamic, String> {
        let bytes = fs::read(program).map_err(|e| format!("the linked program: {e}"))?;
        let mut dynamic = Self::parse(&bytes).map_err(|e| format!("the linked program: {e}"))?;
        if indexed {
            if cfg!(target_os = "macos") {
                let file = object::File::parse(&*bytes).map_err(|e| e.to_string())?;
                for symbol in file.exports().map_err(|e| e.to_string())? {
                    let name = std::str::from_utf8(symbol.name()).map_err(|e| e.to_string())?;
                    dynamic.exports.push(canonical_name(name, true));
                }
            }
            dynamic.exports.sort();
        }
        Ok(dynamic)
    }

    fn parse(bytes: &[u8]) -> object::Result<Dynamic> {
        let mut dynamic = Dynamic::default();
        let mut library = |name: &[u8]| dynamic.libraries.push(String::from_utf8_lossy(name).into_owned());
        let file = object::File::parse(bytes)?;
        match &file {
            object::File::MachO64(file) => {
                for section in file.sections() {
                    let name = section.name()?;
                    if forge_lto::swift::metadata(name) {
                        dynamic.metadata.push((name.to_owned(), section.size()));
                        if name == "__objc_imageinfo" { dynamic.image_info = section.data()?.to_vec(); }
                    }
                }
                dynamic.metadata.sort();
                let mut commands = file.macho_load_commands()?;
                while let Some(command) = commands.next()? {
                    if let Some(dylib) = command.dylib()? {
                        library(command.string(file.endian(), dylib.dylib.name)?);
                    }
                }
                return Ok(dynamic);
            }
            object::File::Elf64(file) => {
                let (sections, endian) = (file.elf_section_table(), file.endian());
                if let Some((entries, strings)) = sections.dynamic(endian, bytes)? {
                    let strings = sections.strings(endian, bytes, strings)?;
                    for entry in entries.iter().filter(|e| e.tag32(endian) == Some(object::elf::DT_NEEDED)) {
                        library(entry.string(endian, strings)?);
                    }
                }
            }
            _ => {}
        }
        let defined = file.dynamic_symbols().filter(|s| !s.is_undefined());
        dynamic.exports = defined.filter_map(|s| s.name().ok().map(str::to_string)).collect();
        Ok(dynamic)
    }
}

/// What the linker loads `now` must be what it loaded `before`, each object as
/// many times, with the new one in the place of those `merged` into it. A native
/// object that only code without a use asked for can have a constructor, and one
/// the linker did not load can define a symbol in another way.
fn check_loaded(now: &[Loaded], before: &[Loaded], objects: &[Object], merged: &[usize], replacements: &[(PathBuf, Vec<usize>)]) -> Result<(), String> {
    let known: HashSet<&Loaded> = before.iter().collect();
    let by_path: HashMap<_, _> = replacements.iter().map(|(path, members)| (path, members)).collect();
    let mut left: HashMap<&Loaded, Vec<usize>> = HashMap::new();
    for (i, o) in objects.iter().enumerate() {
        left.entry(&o.loaded).or_default().push(i);
    }
    let mut order = Vec::with_capacity(objects.len());
    for l in now {
        // (An archive, or a shared library, is in no place of its own.)
        let is_object = left.contains_key(l);
        if l.member.is_none() && let Some(members) = by_path.get(&l.path) {
            order.extend_from_slice(members);
        } else if !known.contains(l) {
            return Err(format!("the linker would also load {l}"));
        } else if is_object {
            let next = left.get_mut(l).and_then(|of| of.iter().position(|i| !merged.contains(i)).map(|at| of.remove(at)));
            order.push(next.ok_or_else(|| format!("the linker still loads {l}"))?);
        }
    }
    let mut loaded = order.clone();
    loaded.sort_unstable();
    if let Some(i) = (0..objects.len()).find(|i| loaded.binary_search(i).is_err()) {
        let what = if merged.contains(&i) { "the optimized object".to_string() } else { objects[i].loaded.to_string() };
        return Err(format!("the linker does not load {what} any more"));
    }
    if loaded.len() > objects.len() {
        return Err("the linker loads the optimized object more than once".into());
    }
    // Of several weak definitions in native objects, the linker takes the first.
    let first = |order: &mut dyn Iterator<Item = usize>| {
        let mut first: HashMap<&String, usize> = HashMap::new();
        for i in order.filter(|i| !merged.contains(i)) {
            objects[i].symbols.weak.iter().for_each(|name| _ = first.entry(name).or_insert(i));
        }
        first
    };
    let definitions = first(&mut order.iter().copied());
    if let Some((name, i)) = first(&mut (0..objects.len())).into_iter().find(|(name, i)| definitions[name] != *i) {
        return Err(format!("the linker would not take `{name}` from {} any more", objects[i].name));
    }
    // (They are in the order of the first list.)
    order.retain(|&i| objects[i].symbols.constructors);
    if let Some(at) = order.windows(2).find(|at| at[0] > at[1]) {
        return Err(format!("the constructors of {} would run before those of {}", objects[at[0]].name, objects[at[1]].name));
    }
    Ok(())
}

/// The program must export what it did: no symbol of an archive that an option
/// hid, and each one that an object defines. (The linker's own come and go with
/// what the code uses, such as the copies of variables of shared libraries.)
///
/// And it must load the same shared libraries, which can have constructors:
/// with `--as-needed`, one that only code without a use asked for goes. Not
/// those of the language, where a program cannot tell.
fn check_dynamic(now: &Dynamic, before: &Dynamic, objects: &[Object]) -> Result<(), String> {
    let (new, old): (HashSet<&String>, HashSet<&String>) = (now.exports.iter().collect(), before.exports.iter().collect());
    if let Some(name) = now.exports.iter().find(|n| !old.contains(n)) {
        return Err(format!("the program would also export `{name}`"));
    }
    if !before.exports.is_empty() {
        let defined: HashSet<&String> = objects.iter().flat_map(|o| o.symbols.defined()).collect();
        if let Some(name) = before.exports.iter().find(|n| !new.contains(n) && defined.contains(n)) {
            return Err(format!("the program would not export `{name}` any more"));
        }
    }
    let of_the_language = |library: &str| {
        let name = library.rsplit('/').next().unwrap_or(library);
        ["libc.", "libm.", "libgcc_s.", "libstdc++.", "libc++.", "libc++abi.", "libatomic."].iter().any(|l| name.starts_with(l))
    };
    match before.libraries.iter().find(|l| !now.libraries.contains(l) && !of_the_language(l)) {
        Some(library) => Err(format!("the program would not load {library} any more")),
        None => Ok(()),
    }
}

/// The dependency file of the link of the original objects, for the output of
/// the last one.
fn rewrite_dependencies(file: &Path, before: &[u8]) -> Result<(), String> {
    let wrong = || format!("{}: not a dependency file", file.display());
    let now = fs::read(file).map_err(|_| wrong())?;
    let colon = |text: &[u8]| memchr::memmem::find(text, b": \\\n").ok_or_else(wrong);
    let text = [&now[..colon(&now)?], &before[colon(before)?..]].concat();
    fs::write(file, text).map_err(|e| format!("{}: {e}", file.display()))
}

// -------------------------------------------------------------- optimization

/// What the code generator is told, besides the module.
#[derive(Debug, Clone)]
struct Target {
    triple: String,
    frames: Frames,
    /// The objects have unwind tables.
    unwind: bool,
}

impl Target {
    fn check_rust(&self, object: &Object, unit: &Admitted, darwin: bool) -> Result<(), String> {
        let compatible = if darwin {
            // rustc can target an older deployment floor than the driver.
            // Check the indexed triple against the actual Mach-O load command.
            let (major, minor, patch) = forge::Triple::parse(&unit.triple)?.os_version.ok_or("no Rust deployment target")?;
            let version = u32::from(major) << 16 | u32::from(minor) << 8 | u32::from(patch);
            unit.triple.starts_with("arm64-apple-macosx") && macos_version(&object.bytes) == Some(version)
                && Some((major, minor, patch)) <= forge::Triple::parse(&self.triple)?.os_version
        } else {
            unit.triple == self.triple
        };
        if !compatible || self.frames == Frames::Always {
            return Err(format!("{} has incompatible Rust target or frame-pointer policy ({}, {})", object.name, unit.triple, self.triple));
        }
        Ok(())
    }

    /// That of the objects Forge compiled.
    fn of<'a>(objects: impl Iterator<Item = &'a Object>, darwin: bool) -> Result<Target, String> {
        let (mut arch, mut oldest, mut frames, mut unwind) = (None, 0, Frames::default(), false);
        for o in objects {
            let Some(payload) = forge::read_ir_payload(&o.bytes) else { continue };
            frames = frames.max(c_payload::frames(payload).map_err(|e| format!("{}: {e}", o.name))?);
            let file = object::File::parse(&*o.bytes).map_err(|e| format!("{}: {e}", o.name))?;
            let this = file.architecture();
            if arch.replace(this).is_some_and(|other| other != this) {
                return Err("objects for several processors".into());
            }
            unwind |= file.sections().any(|s| s.size() > 0 && matches!(s.name(), Ok(".eh_frame" | "__eh_frame" | "__compact_unwind")));
            if darwin {
                oldest = oldest.max(macos_version(&o.bytes).ok_or_else(|| format!("{} is not for macOS", o.name))?);
            }
        }
        let arch = match arch {
            Some(object::Architecture::Aarch64) => "aarch64",
            Some(object::Architecture::X86_64) => "x86_64",
            Some(_) => return Err("another processor".into()),
            None => return Err("no object has Forge's IR".into()),
        };
        let triple = match darwin {
            true => {
                let arch = if arch == "aarch64" { "arm64" } else { arch };
                format!("{arch}-apple-macosx{}.{}.{}", oldest >> 16, oldest >> 8 & 0xff, oldest & 0xff)
            }
            false if cfg!(target_env = "musl") => format!("{arch}-unknown-linux-musl"),
            false => format!("{arch}-unknown-linux-gnu"),
        };
        Ok(Target { triple, frames, unwind })
    }
}

/// The oldest macOS an object is for, as it writes it.
fn macos_version(bytes: &[u8]) -> Option<u32> {
    let header = object::macho::MachHeader64::<object::Endianness>::parse(bytes, 0).ok()?;
    let endian = header.endian().ok()?;
    let mut commands = header.load_commands(endian, bytes, 0).ok()?;
    while let Ok(Some(command)) = commands.next() {
        if let Ok(Some(version)) = command.build_version() {
            return (version.platform.get(endian) == object::macho::PLATFORM_MACOS).then(|| version.minos.get(endian));
        }
    }
    None
}

/// What the cache keeps with the object, for the link after it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Report {
    merged: Vec<usize>,
    /// Objects with a module that stay native, and why.
    left: Vec<(usize, String)>,
    functions: usize,
    internalized: usize,
    debug: bool,
}

impl Report {
    fn write(&self) -> String {
        let merged: Vec<String> = self.merged.iter().map(usize::to_string).collect();
        let mut text = format!("{}\t{}\t{}\t{}\n", merged.join(" "), self.functions, self.internalized, u8::from(self.debug));
        for (i, why) in &self.left {
            text += &format!("{i}\t{}\n", super::one_line(why));
        }
        text
    }

    /// `objects`: how many there are.
    fn parse(text: &str, objects: usize) -> Option<Report> {
        let mut lines = text.lines();
        let mut first = lines.next()?.split('\t');
        let merged = first.next()?.split(' ').map(|n| n.parse().ok().filter(|&n| n < objects)).collect::<Option<Vec<usize>>>()?;
        let mut number = || first.next()?.parse::<usize>().ok();
        let (functions, internalized, debug) = (number()?, number()?, number()? == 1);
        let left = lines.map(|l| l.split_once('\t').and_then(|(i, why)| Some((i.parse().ok().filter(|&i| i < objects)?, why.to_string()))));
        Some(Report { merged, left: left.collect::<Option<_>>()?, functions, internalized, debug })
    }
}

struct LinkCache<'a> {
    store: &'a Store,
    settings: &'a str,
    output: &'a str,
    scratch: &'a Path,
    plan: Option<HubLink<'a>>,
}

struct Optimized {
    report: Report,
    /// The original inputs represented by each path in the second load map.
    replacements: Vec<(PathBuf, Vec<usize>)>,
    hits: usize,
    restored: usize,
}

impl LinkCache<'_> {
    fn whole(&self, launch: &Launch<'_>, objects: &[Object], target: Target, visible: Visible,
        rust: BTreeMap<usize, Admitted>, started: Instant) -> Result<Optimized, String> {
        let index = self.plan.and_then(|plan| plan.index);
        let merged_object = self.scratch.join("forge-lto.o");
        let mut key = object_key(self.settings, objects);
        if let Some(index) = index {
            let mut h = Hasher::derive_key("forge hub native rust fusion v1");
            h.field(key);
            h.field(&index.digest);
            for (&i, unit) in &rust {
                h.field(i.to_le_bytes());
                h.field(&unit.object);
            }
            key = h.hex();
        }
        let cached = restore(self.store, &key, objects, &merged_object);
        let hit = cached.is_some();
        let report = match cached {
            Some(report) => report,
            None => {
                let bodies = if index.is_none() { BodyScope::new(self.store, self.settings, self.output, self.plan) } else { None };
                let modules = rust.into_iter().map(|(i, unit)| (i, unit.module)).collect();
                let (report, object, stats) = optimize(objects, target, visible, bodies, modules)?;
                if launch.explaining() && stats.any_activity() {
                    launch.say(&format!(
                        "link-time optimization: function snapshot hits/total: early {}/{}, bodies {}/{}, codegen {}/{}",
                        stats.early.hits, stats.early.total(), stats.bodies.hits, stats.bodies.total(), stats.codegen.hits, stats.codegen.total(),
                    ));
                }
                write_object(&merged_object, &object).map_err(|e| format!("cannot write the object: {e}"))?;
                save(self.store, &key, &merged_object, object, &report.write(), started.elapsed().as_millis() as u64);
                report
            }
        };
        let replacements = vec![(merged_object, report.merged.clone())];
        let restored = if hit { report.functions } else { 0 };
        Ok(Optimized { report, replacements, hits: usize::from(hit), restored })
    }
}

/// Shared by whole programs, closed components and function snapshots.
fn link_settings(target: &Target, visible: &Visible) -> Option<String> {
    let mut h = Hasher::derive_key("forge cc link-time optimization settings v2");
    h.field(salt(Lang::C, Path::new(""), true)?);
    // The compiler salt includes the binary, backend and FORGE_* codegen
    // switches. The wrapper's private profile and allocator IDs need separate
    // fields. A standalone invocation can change a profile at the same path.
    for name in [
        crate::wrapper::PGO_USE_ID_ENV, crate::allocator::ENV_ALLOCATOR, crate::allocator::ENV_ALLOC_MODE,
        crate::allocator::ENV_ALLOC_LAYOUT_ID, crate::allocator::ENV_ALLOC_ARCHIVE,
        &crate::allocator::alloc_id_env_name(&target.triple), &crate::allocator::alloc_plan_env_name(&target.triple),
    ] {
        h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    if let Some(path) = std::env::var_os(crate::wrapper::PGO_USE_ENV).filter(|p| !p.is_empty()) {
        let path = Path::new(&path);
        // Native LTO does not consume this profile. A read failure must
        // still allow optimization and stay distinct from any later bytes.
        let profile = if path.is_dir() {
            ir::pgo::PgoProfile::load(path).ok().map(|p| p.write_bytes())
        } else {
            fs::read(path).ok()
        };
        if let Some(data) = profile {
            h.field("profile");
            h.field(data);
        } else {
            h.field("unavailable");
        }
    }
    h.field(&target.triple);
    h.field([target.frames as u8, target.unwind as u8, visible.exported as u8, visible.united as u8]);
    let mut names: Vec<&String> = visible.names.iter().collect();
    names.sort_unstable();
    h.field((names.len() as u64).to_le_bytes());
    names.iter().for_each(|n| h.field(n));
    Some(h.hex())
}

/// Everything the object of the program depends on.
fn object_key(settings: &str, objects: &[Object]) -> String {
    let mut h = Hasher::derive_key("forge store v2 forge cc link-time optimization");
    h.field(settings);
    for o in objects {
        let payload = if o.ours { forge::read_ir_payload(&o.bytes) } else { None };
        // (The reasons name the objects, not the paths.)
        h.field([payload.is_some() as u8, o.symbols.constructors as u8, o.symbols.foreign as u8]);
        h.field((o.symbols.sections.len() as u64).to_le_bytes());
        o.symbols.sections.iter().for_each(|(name, size)| {
            h.field(name);
            h.field(size.to_le_bytes());
        });
        h.field(payload.unwrap_or_default());
        for list in [&o.symbols.strong, &o.symbols.weak, &o.symbols.used] {
            h.field((list.len() as u64).to_le_bytes());
            list.iter().for_each(|n| h.field(n));
        }
    }
    h.hex()
}

fn restore(store: &Store, key: &str, objects: &[Object], to: &Path) -> Option<Report> {
    store.manifests(key).find_map(|(path, m)| {
        let [object] = m.outputs.as_slice() else { return None };
        let report = Report::parse(&String::from_utf8(store.read_replay(&m.stderr).ok()?).ok()?, objects.len())?;
        fs::write(to, store.read_blob(&object.sha).ok()?).ok()?;
        store.touch(&path);
        Some(report)
    })
}

fn save(store: &Store, key: &str, file: &Path, object: Vec<u8>, report: &str, ms: u64) -> Option<()> {
    save_hashed(store, key, file, HashedBytes::new(object), report, ms)
}

fn save_hashed(store: &Store, key: &str, file: &Path, hashed: HashedBytes, report: &str, ms: u64) -> Option<()> {
    let _lock = store.write_lock().ok()??;
    store.ingest_hashed_file(file, &hashed).ok()?;
    let (sha, size) = (hashed.sha().to_string(), hashed.bytes().len() as u64);
    let manifest = Manifest {
        crate_name: "native".into(),
        created: store::now_secs(),
        compile_ms: ms,
        outputs: vec![Output { rel: "object".into(), sha: sha.clone(), size, exec: false }],
        stderr: store.ingest_replay(report.as_bytes()).ok()?,
        ..Manifest::default()
    };
    store.write_manifest(key, &sha, &manifest).ok()
}

/// Where the functions of a program are, for the next time it is linked with
/// some of them changed ([`forge::ir::body_cache`]).
struct BodyScope {
    dir: PathBuf,
    key: Hasher,
}

impl BodyScope {
    fn new(store: &Store, settings: &str, output: &str, plan: Option<HubLink<'_>>) -> Option<Self> {
        let mut key = Hasher::derive_key("forge store v2 forge cc link-time optimization, functions");
        key.field(settings);
        let product = if let Some(plan) = plan {
            key.field("hub");
            key.field(serde_json::to_vec(&(plan.target, plan.exports, plan.required)).ok()?);
            plan.product
        } else {
            key.field("cc");
            Path::new(output)
        };
        key.field(std::path::absolute(product).ok()?.as_os_str().as_encoded_bytes());
        Some(Self { dir: store.lto_dir(), key })
    }

    fn path(self, module: &ir::Module, level: u8, size: ir::OptSize) -> PathBuf {
        let Self { dir, mut key } = self;
        key.field([level, size as u8]);
        // Keep distinct CPU feature sets apart without keying on the list of
        // functions. Each body key also covers the declarations it reaches.
        let mut features = BTreeSet::new();
        for f in &module.decls.funcs {
            features.insert(f.target_features());
        }
        for set in features {
            key.field((set.len() as u64).to_le_bytes());
            set.iter().for_each(|feature| key.field(feature));
        }
        let key = key.hex();
        dir.join(&key[..2]).join(key)
    }
}

/// One object for the objects of the program that have a module.
fn optimize(
    objects: &[Object],
    target: Target,
    visible: Visible,
    bodies: Option<BodyScope>,
    mut rust: BTreeMap<usize, ir::Module>,
) -> Result<(Report, Vec<u8>, BodyCacheStats), String> {
    let modules: Vec<Mutex<Result<Option<ir::Module>, String>>> = (0..objects.len()).map(|i| Mutex::new(Ok(rust.remove(&i)))).collect();
    let next = AtomicUsize::new(0);
    ir::threads::run(objects.len(), || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some((o, module)) = objects.get(i).zip(modules.get(i)) else { break };
            if let Some(payload) = forge::read_ir_payload(&o.bytes).filter(|_| o.ours) {
                *module.lock().unwrap_or_else(|e| e.into_inner()) = read_member(payload);
            }
        }
    });
    let (mut inputs, mut refused) = (Vec::with_capacity(objects.len()), Vec::new());
    for (i, (o, module)) in objects.iter().zip(modules).enumerate() {
        let module = module.into_inner().unwrap_or_else(|e| e.into_inner());
        match &module {
            Ok(None) if o.ours && forge::read_ir_payload(&o.bytes).is_some() => {
                refused.push((i, "its IR is not for link-time optimization".to_string()));
            }
            Err(why) => refused.push((i, why.clone())),
            Ok(_) => {}
        }
        inputs.push(Input { name: o.name.clone(), symbols: o.symbols.clone(), module: module.unwrap_or_default() });
    }
    let (mut report, object, stats) = guarded_compile(inputs, target, visible, bodies)?;
    report.left.append(&mut refused);
    Ok((report, object, stats))
}

fn guarded_compile(inputs: Vec<Input>, target: Target, visible: Visible, bodies: Option<BodyScope>) -> Result<(Report, Vec<u8>, BodyCacheStats), String> {
    let modules = inputs.iter().filter(|i| i.module.is_some()).count();
    // Each source had as much for itself.
    let limit = timeout().saturating_mul(u32::try_from(modules.max(1)).unwrap_or(u32::MAX));
    let work = move || compile(inputs, target, visible, bodies);
    guarded(limit, work).map_err(|f| {
        if f.expired {
            // Its threads go on until this process ends.
            ir::threads::surrender();
        }
        f.reason
    })
}

fn compile(inputs: Vec<Input>, target: Target, visible: Visible, bodies: Option<BodyScope>) -> Result<(Report, Vec<u8>, BodyCacheStats), String> {
    let mut program = program::link(inputs, &visible)?;
    let module = std::mem::take(&mut program.module);
    let report = Report {
        merged: std::mem::take(&mut program.merged),
        left: std::mem::take(&mut program.left),
        functions: module.bodies.iter().zip(&module.decls.funcs).filter(|(body, f)| body.is_some() && f.linkage.is_definition()).count(),
        internalized: program.internalized,
        debug: module.decls.debug.is_some(),
    };
    let level = program::level(&module);
    let (object, stats) = codegen(module, target, level, bodies, Codegen::Program)?;
    program.check(&Symbols::read(&object).ok_or("the optimized object cannot be read")?)?;
    Ok((report, object, stats))
}

enum Codegen {
    Program,
    Caller { swift: bool },
}

fn codegen(module: ir::Module, target: Target, (level, size): (u8, ir::OptSize), bodies: Option<BodyScope>, mode: Codegen)
    -> Result<(Vec<u8>, BodyCacheStats), String>
{
    let frames = match target.frames {
        Frames::MayOmit => FramePointers::MayOmit,
        Frames::NonLeaf => FramePointers::NonLeaf,
        Frames::Always => FramePointers::Always,
    };
    let unwind = target.unwind || module.decls.personality.is_some();
    let mut opts = options(target.triple, level, size, frames);
    opts.verify = matches!(mode, Codegen::Caller { .. });
    if matches!(mode, Codegen::Caller { swift: true }) {
        opts.inline_policy = crate::ir_front_end::swift_inline_policy(opts.inline_policy);
    }
    opts.fold_identical = false;
    let path = bodies.map(|scope| scope.path(&module, level, size));
    let (object, stats) = with_body_cache_opts(path, Default::default(), || {
        if unwind { forge::compile_module(module, &opts) } else { forge::compile_module_without_unwind_tables(module, &opts) }
    });
    let object = object.map_err(|e| format!("code generation: {e}"))?;
    Ok((object, stats))
}

#[cfg(test)]
#[path = "forge_cc_lto_tests.rs"]
mod tests;
