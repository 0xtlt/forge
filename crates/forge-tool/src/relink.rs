//! Checkout-local dev edit loop. Never publish a retained SVH (or a unit
//! compiled against one) as the result of a clean build.

mod items;
mod link;
pub(crate) mod macros;
mod metadata;

use crate::front::{CargoArgs, Kind};
use crate::hash::{self, Hasher};
use crate::wrapper::{self, Ctx, Invocation};
use crate::{inputs, store};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

pub(crate) const ENV: &str = "FORGE_EXPERIMENTAL_RELINK";
pub(crate) const ACTIVE: &str = "__FORGE_RELINK";
pub(crate) const PROOF: &str = "__FORGE_RELINK_PROOF";
/// Where the backend keeps the identities of items and the file numbers.
/// Also asks for what it uses of other crates.
pub(crate) const NUMBERS: &str = "__FORGE_RELINK_NUMBERS";
const VERIFY: &str = "__FORGE_RELINK_VERIFY";
const DIRECTORY: &str = ".forge-relink";

pub(crate) fn strip(cmd: &mut Command) {
    cmd.env_remove(ACTIVE)
        .env_remove(VERIFY)
        .env_remove(PROOF)
        .env_remove(NUMBERS)
        .env_remove(ENV);
}

/// All of this was checked against one compiler, the links it replays too. For
/// any other, the plugin is built without its half.
fn supports(version: &str) -> bool {
    let commit = include_str!("../../rustc_codegen_forge/src/relink/rustc-commit").trim();
    version
        .lines()
        .any(|line| line.strip_prefix("commit-hash: ") == Some(commit))
}

/// `version` is what `rustc -vV` says.
pub(crate) fn configure(
    cmd: &mut Command,
    parsed: &CargoArgs,
    kind: Kind,
    dev_dylib: bool,
    version: &str,
) {
    strip(cmd);
    if cfg!(any(target_os = "macos", target_os = "linux"))
        && supports(version)
        && !dev_dylib
        && !parsed.llvm
        && match kind {
            Kind::Codegen | Kind::Tests => true,
            Kind::Check => matches!(parsed.subcommand.as_deref(), Some("check" | "c" | "clippy")),
            Kind::Plain => false,
        }
        && matches!(parsed.profile.as_str(), "dev" | "test")
        && let Ok(mode) = env::var(ENV)
        && matches!(mode.as_str(), "1" | "verify")
    {
        cmd.env(ACTIVE, "1");
        if mode == "verify" {
            cmd.env(VERIFY, "1");
        }
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    config: String,
    // The same without the dependencies, and what was used of those.
    common: String,
    uses: Option<Uses>,
    #[serde(skip)]
    new_uses: Option<Vec<items::Use>>,
    inputs: String,
    depinfo: String,
    stderr: String,
    // Required even for a link plan. An absent record (including older
    // state formats) must never be interpreted as a clean expansion.
    // `Ok` has a digest of what the macros read which dep-info leaves out.
    expansions: Result<BTreeMap<String, String>, String>,
    output: Output,
}

#[derive(Serialize, Deserialize)]
struct Uses {
    digest: String,
    // Of the file with every read, which only a changed dependency needs.
    reads: String,
}

#[derive(Serialize, Deserialize)]
enum Output {
    Library(Box<Archive>),
    Executable(link::Plan),
}

#[derive(Default, Serialize, Deserialize)]
struct Archive {
    // The interface of the *retained* rmeta, never the last proposed one.
    interface: metadata::Interface,
    // The digest of the shared instances it lists. Every dependent loads
    // this state, so they have a file of their own.
    instances: String,
    #[serde(skip)]
    new_instances: Option<Vec<u8>>,
    // rustc kept this metadata from older sources, so the interface is not
    // proven to describe it. It can only confirm what is already retained.
    #[serde(skip)]
    outdated: bool,
    metadata: String,
    // Incremental rustc can emit the same bytes after a protected
    // column changes. Carry the generation across proven matches only.
    generation: String,
    generated: String,
    // What a dependent that tracks items goes by if this has no item map.
    tracked: Option<String>,
    // The content hash of the item map.
    map: Option<String>,
    // Verify builds present fresh metadata to rustc. For just this Cargo
    // invocation, also propagate the identity we *would* have retained.
    candidate: Option<(PathBuf, String)>,
    meta_stamp: String,
    lib_stamp: String,
    saved_meta: String,
    saved_lib: String,
    // Of a check, which writes no rlib.
    #[serde(default)]
    check: bool,
}

impl Archive {
    fn identity(&self, config: &str) -> String {
        let mut h = Hasher::derive_key("forge relink dependency v1");
        h.field(config);
        h.field(&self.metadata);
        h.field(&self.generation);
        h.hex()
    }
}

// Only the current Cargo session can see an in-flight dependency. It
// identifies the metadata, never an archive that may not exist yet.
fn pending(ctx: &Ctx, meta: &Path) -> Option<PathBuf> {
    let id = hash::hex_of(meta.as_os_str().as_encoded_bytes());
    Some(ctx.session.as_ref()?.parent()?.join(format!("relink-{id}")))
}

fn announce(path: &Path, id: &str, archive: &Archive, config: &str) {
    let actual = archive.identity(config);
    let candidate = archive.candidate.as_ref().map_or(&actual, |(_, key)| key);
    let tracked = archive.tracked.as_ref().unwrap_or(&actual);
    if let Ok(body) = serde_json::to_string(&(id, &archive.metadata, &actual, candidate, tracked)) {
        let _ = write_checked(path, &body);
    }
}

fn write_checked(path: &Path, body: &str) -> Option<String> {
    let digest = hash::hex_of(body.as_bytes());
    wrapper::write_artifact_record(path, &format!("{digest}\n{body}")).ok()?;
    Some(digest)
}

fn read_checked(path: &Path) -> Option<(String, String)> {
    let text = fs::read_to_string(path).ok()?;
    let (digest, body) = text.split_once('\n')?;
    hash::matches(body.as_bytes(), digest).then(|| (digest.to_owned(), body.to_owned()))
}

/// What identifies a dependency: now, had verification retained it, and for
/// dependents that track items.
struct Known {
    actual: String,
    candidate: String,
    tracked: String,
}

fn miss(ctx: &Ctx, name: &str, reason: &str) {
    if env::var_os("FORGE_VERBOSE").is_some() {
        wrapper::session_line(ctx, "relink: compiled", name, 0, 0, reason);
    }
}

pub(crate) fn ineligible(ctx: &Ctx, name: &str, reason: &str) {
    if env::var_os("FORGE_VERBOSE").is_some() {
        miss(ctx, name, &format!("ineligible: {reason}"));
    }
}

fn stamp(path: &Path) -> Option<String> {
    Some(store::FileIdentity::from_path(path)?.stamp_string())
}

/// What identifies this metadata. Cargo sets the time of what a check wrote,
/// perhaps after its dependents have started: rustc's hash of the crate has to
/// do. A file in its place would be another one.
fn meta_stamp(meta: &Path, check: bool) -> Option<String> {
    if !check || meta.extension().is_none_or(|ext| ext != "rmeta") {
        return stamp(meta);
    }
    let id = store::FileIdentity::from_path(meta)?;
    let svh = items::svh(meta)?;
    Some(format!("{CHECKED}{}:{}:{}:{svh:x}", id.dev, id.ino, id.len))
}

const CHECKED: &str = "check:";

/// What identifies it now, in the way of `known`.
fn restamp(meta: &Path, known: &str) -> Option<String> {
    meta_stamp(meta, known.starts_with(CHECKED))
}

/// A check writes no rlib.
fn lib_stamp(meta: &Path, check: bool) -> Option<String> {
    if check {
        return Some(String::new());
    }
    stamp(&meta.with_extension("rlib"))
}

// Cargo clears out/ *before* starting the wrapper, including on an edit.
// Its per-unit parent survives; never mix classic shared deps/ directories.
fn directory(out: &Path) -> Option<PathBuf> {
    (out.file_name()? == "out" && out.parent()?.join("fingerprint").is_dir())
        .then(|| out.with_file_name(DIRECTORY))
}

// A path dependency outside the workspace (or a patched registry graph)
// can itself depend on a workspace unit. Cargo names direct dependencies
// via --extern and supplies transitive ones via -L dependency.
pub(crate) fn uses_private_outputs(inv: &Invocation<'_>) -> bool {
    inv.externs
        .iter()
        .filter_map(|dep| Path::new(dep.path?).parent())
        .chain(inv.dep_dirs.iter().map(Path::new))
        .any(|dir| {
            dir.file_name().is_some_and(|name| name == "out")
                && dir.with_file_name(DIRECTORY).try_exists().unwrap_or(true)
        })
}

impl State {
    /// Would the macros of this unit still see the same files?
    fn same_expansions(&self) -> Result<(), String> {
        let known = self
            .expansions
            .as_ref()
            .map_err(|hidden| format!("ineligible: {hidden}"))?;
        for (krate, digest) in known {
            match macros::inputs(krate, &self.depinfo, inputs::now()) {
                Some(today) if today == *digest => {}
                Some(_) => return Err(format!("other files for {krate}")),
                None => return Err(format!("ineligible: unknown inputs of a macro: {krate}")),
            }
        }
        Ok(())
    }

    fn load(dir: &Path) -> Option<Self> {
        serde_json::from_str(&read_checked(&dir.join("state"))?.1).ok()
    }

    fn uses(&self, dir: &Path) -> Option<Vec<items::Use>> {
        let known = self.uses.as_ref()?;
        let (digest, body) = read_checked(&dir.join("uses"))?;
        if digest != known.digest || stamp(&dir.join("reads"))? != known.reads {
            return None;
        }
        serde_json::from_str(&body).ok()
    }

    fn dependency(ctx: &Ctx, meta: &Path, verify: Option<&Path>) -> Option<Known> {
        if let Some(path) = pending(ctx, meta)
            && let Some((_, body)) = read_checked(&path)
        {
            let (id, digest, actual, candidate, tracked): (String, String, _, _, _) =
                serde_json::from_str(&body).ok()?;
            // Creating the incremental hardlink changes ctime after publication.
            if restamp(meta, &id)? == id || hash::matches(&fs::read(meta).ok()?, &digest) {
                return Some(Known {
                    actual,
                    candidate,
                    tracked,
                });
            }
        }
        let state = Self::load(&directory(meta.parent()?)?)?;
        let Output::Library(lib) = state.output else {
            return None;
        };
        if meta_stamp(meta, lib.check)? != lib.meta_stamp
            || lib_stamp(meta, lib.check)? != lib.lib_stamp
        {
            return None;
        }
        let actual = lib.identity(&state.config);
        let candidate = match lib.candidate {
            Some((session, key)) if verify == Some(&session) => key,
            _ => actual.clone(),
        };
        let tracked = lib.tracked.unwrap_or_else(|| actual.clone());
        Some(Known {
            actual,
            candidate,
            tracked,
        })
    }

    fn save(&mut self, dir: &Path, meta: &Path, fresh: bool) -> Option<()> {
        if let Output::Library(archive) = &mut self.output {
            archive.meta_stamp = meta_stamp(meta, archive.check)?;
            archive.lib_stamp = lib_stamp(meta, archive.check)?;
            if let Some(instances) = archive.new_instances.take() {
                fs::write(dir.join("instances"), instances).ok()?;
            }
            if fresh {
                archive.saved_meta = snapshot(meta, &dir.join("meta"))?;
                if !archive.check {
                    let lib = meta.with_extension("rlib");
                    archive.saved_lib = snapshot(&lib, &dir.join("lib"))?;
                }
            }
        }
        if let Some(uses) = self.new_uses.take() {
            let digest = write_checked(&dir.join("uses"), &serde_json::to_string(&uses).ok()?)?;
            let reads = stamp(&dir.join("reads"))?;
            self.uses = Some(Uses { digest, reads });
        }
        write_checked(&dir.join("state"), &serde_json::to_string(self).ok()?)?;
        Some(())
    }
}

struct Key {
    common: String,
    actual: String,
    candidate: String,
}

fn configuration(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    verify: Option<&Path>,
) -> Result<Key, &'static str> {
    let mut h = Hasher::derive_key("forge relink invocation v1");
    let cwd = env::current_dir().map_err(|_| "unknown working directory")?;
    h.field(cwd.to_str().ok_or("non-UTF-8 working directory")?);
    h.field(&ctx.rustc_id);
    h.field(&ctx.backend_id);
    if let [wrapper, _] = compiler {
        h.field(stamp(Path::new(wrapper)).ok_or("unreadable compiler wrapper")?);
    }
    h.field(env::var(inv.config_scope(ctx).env()).map_err(|_| "missing Forge configuration")?);
    let manifest = env::var_os("CARGO_MANIFEST_PATH").ok_or("missing CARGO_MANIFEST_PATH")?;
    h.field(
        inputs::digest(Path::new(&manifest))
            .ok_or("unreadable manifest")?
            .as_bytes(),
    );
    h.field(sdkroot.unwrap_or_default());
    if inv.is_link() {
        h.field(env::var("PATH").map_err(|_| "missing or non-UTF-8 linker PATH")?);
    }
    for arg in compiler.iter().chain(args).chain(extra) {
        h.field(arg);
    }
    let mut vars = env::vars_os()
        .filter(|(k, _)| k.to_str().is_some_and(wrapper::tracks_env))
        .collect::<Vec<_>>();
    vars.sort();
    for (k, v) in vars {
        h.field(k.as_encoded_bytes());
        h.field(v.as_encoded_bytes());
    }
    if let Some(dir) = env::var_os("OUT_DIR") {
        // A script that ran again can have done more than change its stdout.
        let (transcript, _) =
            inputs::transcript(Path::new(&dir)).ok_or("missing build script transcript")?;
        h.field(stamp(&transcript).ok_or("unreadable build script transcript")?);
    }
    let common = h.hex();
    let mut actual = Hasher::derive_key("forge relink graph v1");
    let mut candidate = Hasher::derive_key("forge relink graph v1");
    actual.field(&common);
    candidate.field(&common);
    for dependency in &inv.externs {
        let path = Path::new(dependency.path.ok_or("--extern without path")?);
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .ok_or("unknown --extern file type")?;
        if matches!(ext, "rlib" | "rmeta")
            && let Some(known) = State::dependency(ctx, &path.with_extension("rmeta"), verify)
        {
            // Propagate even a changed proc macro re-exported through an
            // otherwise identical library. A relink changes no Rust SVH.
            actual.field(known.actual);
            candidate.field(known.candidate);
        } else {
            let id = stamp(path).ok_or("unreadable --extern file")?;
            actual.field(&id);
            candidate.field(id);
        }
    }
    Ok(Key {
        common,
        actual: actual.hex(),
        candidate: candidate.hex(),
    })
}

/// The other place where rustc looks for the module in this file. It refuses
/// to choose between two files.
fn other_module_file(file: &Path) -> Option<PathBuf> {
    if file.file_name()? == "mod.rs" {
        let folder = file.parent()?;
        folder.file_name()?;
        Some(folder.with_added_extension("rs"))
    } else {
        (file.extension()? == "rs").then(|| file.with_extension("").join("mod.rs"))
    }
}

fn source_key(depinfo: &str, at: SystemTime) -> Option<String> {
    let (files, vars) = wrapper::parse_depinfo(depinfo);
    let mut h = Hasher::derive_key("forge relink source v2");
    if files.is_empty() {
        return None;
    }
    for path in files {
        let file = Path::new(path.as_ref());
        h.field(path.as_bytes());
        h.field(inputs::digest(file)?.as_bytes());
        if !store::settled(&fs::metadata(file).ok()?, at) {
            return None;
        }
        // Both can be there: `#[path]` names one.
        if let Some(other) = other_module_file(file) {
            match fs::metadata(other) {
                Ok(found) if !store::settled(&found, at) => return None,
                Ok(_) => h.field("two"),
                Err(_) => h.field("one"),
            };
        }
    }
    for (k, value) in vars {
        if k.is_empty() || k.contains('\0') || env::var_os(&k) != value.map(Into::into) {
            return None;
        }
    }
    Some(h.hex())
}

fn object_hashes(archive: &[u8]) -> Option<Vec<String>> {
    let mut objects = Vec::new();
    for member in object::read::archive::ArchiveFile::parse(archive)
        .ok()?
        .members()
    {
        let member = member.ok()?;
        // lib.rmeta-link lists the per-build names of the Rust objects.
        if !matches!(member.name(), b"lib.rmeta" | b"lib.rmeta-link") {
            objects.push(hash::hex_of(member.data(archive).ok()?));
        }
    }
    objects.sort_unstable();
    Some(objects)
}

pub(crate) struct Unit<'a> {
    ctx: &'a Ctx,
    pub(crate) proof: PathBuf,
    inv: &'a Invocation<'a>,
    meta: PathBuf,
    dep: PathBuf,
    dir: PathBuf,
    config: String,
    common: String,
    previous: Option<State>,
    /// Not an incremental build: dependents compare what they use instead of
    /// the whole interface, so nothing keeps the metadata of older sources.
    pub(crate) tracked: bool,
    // What the previous outputs use now and what to patch in their metadata.
    uses: Option<(Vec<items::Use>, items::Changes)>,
    binary: bool,
    /// Writes only metadata.
    check: bool,
    objcopy: Option<(PathBuf, &'static str)>,
    verify_session: Option<&'a Path>,
    verify_link: Option<String>,
    // The symbols of the objects to verify.
    verify_symbols: Vec<items::Symbol>,
    unchanged: bool,
    proposed: Option<(Archive, [u8; 16])>,
    redirect: bool,
    /// Leave the announcement for dependents that start after this unit.
    keep_announcement: bool,
    pub(crate) retained: bool,
}

/// The files in which rustc tells about a unit.
fn records(proof: &Path) -> [PathBuf; 4] {
    ["", "numbers", "map", "reads"].map(|ext| proof.with_extension(ext))
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        for path in records(&self.proof) {
            let _ = fs::remove_file(path);
        }
        if self.redirect {
            let _ = fs::remove_file(self.meta.with_extension("rmeta.forge"));
        }
        if self.binary {
            let _ = fs::remove_file(self.dir.join("args"));
        } else if !self.keep_announcement
            && let Some(path) = pending(self.ctx, &self.meta)
        {
            let _ = fs::remove_file(path);
        }
    }
}

impl<'a> Unit<'a> {
    pub(crate) fn begin(
        ctx: &'a Ctx,
        inv: &'a Invocation<'a>,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        sdkroot: Option<&str>,
        lint: bool,
    ) -> Result<Self, &'static str> {
        let binary = inv.is_link() && matches!(inv.crate_types.as_slice(), [] | ["bin"]);
        let library = !inv.is_test && matches!(inv.crate_types.as_slice(), ["lib" | "rlib"]);
        if let Some(reason) = inv.uncacheable
            && reason != "incremental"
        {
            return Err(reason);
        }
        if inv.has_explicit_lto()
            || env::var("FORGE_LTO").is_ok_and(|v| !matches!(v.as_str(), "0" | ""))
        {
            return Err("LTO");
        }
        if !(binary || library) {
            return Err("unsupported crate type");
        }
        let check = library && inv.is_check();
        if inv.emit.contains(&"link") == check
            || !inv.emit.contains(&"dep-info")
            || inv.emit.contains(&"metadata") != library
            || inv.emit.len() != 1 + usize::from(!check) + usize::from(library)
        {
            return Err("unsupported --emit outputs");
        }
        if check
            && [args, extra]
                .into_iter()
                .any(|args| wrapper::incremental_dir(args).is_some())
        {
            return Err("incremental check");
        }
        for arg in args {
            if arg == "-O" {
                return Err("optimization enabled (-O)");
            }
            if arg.contains("save-temps") || arg.contains("temps-dir") {
                return Err("temporary compiler outputs requested");
            }
            if arg.starts_with("--print") {
                return Err("--print");
            }
        }
        // Even at opt-level 0 a bitcode request can produce Forge LTO
        // sidecars, which are not part of our snapshots.
        let mut bitcode = true;
        let mut objcopy = None;
        let tracked = inv.uncacheable.is_none();
        for (key, value) in wrapper::codegen_options(inv.hashed.iter().copied()) {
            match (key.as_ref(), value) {
                // Optimized code holds more of other crates than their
                // interfaces promise. What it used is known item by item.
                ("opt-level", v) if v != Some("0") && !(tracked && library) => {
                    return Err("nonzero opt-level");
                }
                ("linker-plugin-lto", _) => return Err("linker-plugin LTO"),
                ("profile-generate" | "profile-use", _) => {
                    return Err("profile-guided optimization");
                }
                ("instrument-coverage", _) => return Err("instrumented coverage"),
                ("embed-bitcode", v) => bitcode = v != Some("no"),
                // Don't promise a dSYM, DWP or separate DWARF object.
                ("split-debuginfo", Some("packed")) => return Err("packed split debuginfo"),
                ("split-debuginfo", Some("unpacked"))
                    if cfg!(target_os = "linux") && inv.has_debuginfo() =>
                {
                    return Err("separate DWARF objects");
                }
                ("strip", Some("none")) => objcopy = None,
                ("strip", mode) if binary && cfg!(target_os = "macos") => {
                    let flag = match mode {
                        Some("debuginfo") => "--strip-debug",
                        Some("symbols") => "--strip-all",
                        _ => return Err("unknown strip mode"),
                    };
                    let root = wrapper::rustc_sysroot(
                        ctx,
                        inv,
                        Some(compiler.first().ok_or("missing compiler")?),
                    )
                    .ok_or("unknown rustc sysroot for stripping")?;
                    let tool = root
                        .join("lib/rustlib")
                        .join(&ctx.host)
                        .join("bin/rust-objcopy");
                    if !tool.is_file() {
                        return Err("missing rust-objcopy");
                    }
                    objcopy = Some((tool, flag));
                }
                _ => {}
            }
        }
        if bitcode && !check {
            return Err("embedded bitcode");
        }
        if library
            && !check
            && inv
                .hashed
                .iter()
                .filter_map(|(flag, value)| {
                    let (key, value) = value.split_once('=').unwrap_or((value, ""));
                    (*flag == "-Z" && wrapper::same_flag_name(key, "embed-metadata"))
                        .then_some(value)
                })
                .next_back()
                != Some("no")
        {
            return Err("embedded metadata");
        }
        let verify_session = if env::var_os(VERIFY).is_some() {
            Some(ctx.session.as_deref().ok_or("no verify session")?)
        } else {
            None
        };
        let key = configuration(ctx, inv, compiler, args, extra, sdkroot, verify_session)?;
        let stem = inv.output_stem();
        let meta = inv.out_dir.join(format!("lib{stem}.rmeta"));
        let dep = inv.out_dir.join(format!("{stem}.d"));
        let dir = directory(inv.out_dir).ok_or("no per-unit Cargo output directory")?;
        fs::create_dir_all(&dir).map_err(|_| "cannot create state directory")?;
        if binary
            && let Err(error) = fs::remove_file(dir.join("args"))
            && error.kind() != io::ErrorKind::NotFound
        {
            return Err("cannot retire link command");
        }
        let none = if lint {
            "linted by Clippy"
        } else {
            "no previous state"
        };
        let mut reason = none.to_owned();
        let mut uses = None;
        let mut previous = State::load(&dir).filter(|_| !lint).and_then(|old| {
            if tracked {
                // Nothing but the same sources makes the old outputs useful.
                if let Err(hidden) = old.same_expansions() {
                    reason = hidden;
                    return None;
                }
                if source_key(&old.depinfo, inputs::now()).as_ref() != Some(&old.inputs) {
                    reason = "sources changed".into();
                    return None;
                }
            }
            if tracked && let Some(mut known) = old.uses(&dir) {
                if old.common != key.common {
                    reason = "interface changed: configuration".into();
                    return None;
                }
                match items::compare(ctx, &mut known, &dir.join("reads")) {
                    Ok(changes) => uses = Some((known, changes)),
                    Err(what) => {
                        reason = format!("interface changed: {what}");
                        return None;
                    }
                }
            } else if old.config != key.candidate {
                reason = "interface changed: configuration or dependency".into();
                return None;
            }
            reason = "ineligible: missing or modified saved outputs".into();
            match &old.output {
                Output::Library(a)
                    if library
                        && (!tracked || a.map.is_some())
                        && a.map == items::content(&dir, None)
                        && stamp(&dir.join("meta"))? == a.saved_meta
                        && a.check == check
                        && (check || stamp(&dir.join("lib"))? == a.saved_lib) =>
                {
                    Some(old)
                }
                Output::Executable(plan) if binary && plan.intact() => Some(old),
                _ => None,
            }
        });
        let mut unchanged = previous.as_ref().is_some_and(|old| {
            if tracked {
                return true;
            }
            // This blocks only skipping rustc, not comparing its fresh
            // metadata against the previous interface after expansion.
            if let Err(reason) = old.same_expansions() {
                miss(ctx, inv.crate_name, &reason);
                return false;
            }
            source_key(&old.depinfo, inputs::now()).as_ref() == Some(&old.inputs)
        });
        // The destination is part of rustc's incremental command-line
        // fingerprint. Keep it identical on cold builds, hits and misses.
        let redirect = library && inv.uncacheable == Some("incremental");
        if redirect && meta.to_str().is_none_or(|s| s.contains(',')) {
            return Err("metadata path cannot be passed to --emit");
        }
        retire(&dir).map_err(|_| "cannot retire previous state")?;
        let proof = store::temp_sibling(&meta);
        // What rustc does not write must not be taken for its output.
        for path in records(&proof) {
            match fs::remove_file(path) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => {
                    return Err("cannot clear the place for records of rustc");
                }
                _ => {}
            }
        }
        if tracked
            && library
            && store::copy_new(&dir.join("numbers"), &proof.with_extension("numbers")).is_err()
            && previous.take().is_some()
        {
            // With other numbers the metadata would differ from the saved one.
            unchanged = false;
            reason = "ineligible: missing or modified saved outputs".into();
        }
        if library {
            wrapper::retire_warm_incr_records(inv);
        }
        if previous.is_none() {
            miss(ctx, inv.crate_name, &reason);
        }
        Ok(Self {
            ctx,
            proof,
            inv,
            meta,
            dep,
            dir,
            config: key.actual,
            common: key.common,
            previous,
            tracked,
            uses,
            binary,
            check,
            objcopy,
            verify_session,
            verify_link: None,
            verify_symbols: Vec::new(),
            unchanged,
            proposed: None,
            redirect,
            keep_announcement: false,
            retained: false,
        })
    }

    // Restore everything before announcing *any* artifact. The ordinary
    // wrapper epilogue adds the current configuration dependencies to .d.
    pub(crate) fn reuse(&mut self, extra: &mut Vec<String>) -> bool {
        if self.unchanged && self.verify_session.is_none() {
            if self.restore().is_some() {
                return true;
            }
            ineligible(
                self.ctx,
                self.inv.crate_name,
                "cannot restore outputs or replay link",
            );
            self.unchanged = false;
        }
        if self.unchanged
            && let Some(symbols) = self.symbols(&self.dir.join("lib"), true, items::symbol)
        {
            self.verify_symbols = symbols;
        }
        if self.binary {
            if self.unchanged
                && let Some(State {
                    output: Output::Executable(plan),
                    ..
                }) = &self.previous
            {
                self.verify_link = plan.digest();
            }
            link::prepare(&self.dir, extra);
        }
        false
    }

    fn restore(&mut self) -> Option<()> {
        let old = self.previous.as_mut()?;
        if let Some((uses, changes)) = self.uses.take() {
            old.config.clone_from(&self.config);
            old.new_uses = Some(uses);
            if let Output::Library(library) = &mut old.output
                && !(changes.hashes.is_empty() && changes.numbers.is_empty())
            {
                let saved = self.dir.join("meta");
                let mut bytes = fs::read(&saved).ok()?;
                metadata::rehash(&mut bytes, &changes.hashes)?;
                metadata::renumber(&mut bytes, &changes.numbers)?;
                wrapper::write_artifact_record(&saved, &bytes).ok()?;
                library.saved_meta = stamp(&saved)?;
                library.metadata = hash::hex_of(&bytes);
            }
        }
        let event = match &old.output {
            Output::Library(library) => {
                restore(&self.dir.join("meta"), &self.meta).ok()?;
                let lib = self.meta.with_extension("rlib");
                if !self.check {
                    restore(&self.dir.join("lib"), &lib).ok()?;
                }
                for path in [Some(&self.meta), (!self.check).then_some(&lib)]
                    .into_iter()
                    .flatten()
                {
                    wrapper::write_macro_records(self.inv, path, stamp(path).as_deref());
                }
                if let Some(map) = &library.map {
                    items::announce(&self.dir, &self.meta, map, self.check)?;
                }
                "relink: reused"
            }
            Output::Executable(plan) => {
                let bin = self.dep.with_extension("");
                if bin.exists() || !plan.run(&bin) {
                    return None;
                }
                if let Some((tool, flag)) = &self.objcopy
                    && !(*flag == "--strip-debug" && plan.strips_debug())
                {
                    let mut cmd = Command::new(tool);
                    strip(&mut cmd);
                    crate::s3::strip_child_env(&mut cmd);
                    if !cmd.arg(flag).arg(&bin).output().ok()?.status.success() {
                        return None;
                    }
                }
                "relink: linked"
            }
        };
        wrapper::write_artifact_record(&self.dep, &old.depinfo).ok()?;
        old.save(&self.dir, &self.meta, false);
        wrapper::session_line(self.ctx, event, self.inv.crate_name, 0, 0, "");
        let _ = io::stderr().write_all(old.stderr.as_bytes());
        Some(())
    }

    pub(crate) fn await_proof(&self) -> bool {
        !self.binary && (self.tracked || self.previous.is_some())
    }

    pub(crate) fn redirect(&self) -> Option<String> {
        // rustc_interface::Linker hardlinks metadata into the incremental
        // cache *after* join_codegen. It needs the fresh SVH even when
        // Cargo and every downstream consumer need the previous SVH.
        self.redirect
            .then(|| format!("--emit=metadata={}.forge", self.meta.display()))
    }

    // The private session also identifies the cold publication, when
    // dependents can start before our interface proof is available.
    fn fresh(&self, meta: &[u8]) -> Option<Archive> {
        Some(Archive {
            metadata: hash::hex_of(meta),
            generation: hash::hex_of(self.ctx.session.as_ref()?.as_os_str().as_encoded_bytes()),
            check: self.check,
            ..Archive::default()
        })
    }

    fn archive(&self, meta: &[u8]) -> Option<(Archive, [u8; 16])> {
        let proof = fs::read(&self.proof).ok()?;
        let (outdated, interface, instances) = metadata::interface(&proof)?;
        let archive = Archive {
            interface,
            instances: hash::hex_of(instances),
            new_instances: Some(instances.to_owned()),
            outdated,
            ..self.fresh(meta)?
        };
        Some((archive, meta.get(metadata::SVH)?.try_into().ok()?))
    }

    fn keeps_instances(&self, old: &Archive, new: &Archive) -> bool {
        old.instances == new.instances
            || new.new_instances.as_ref().is_some_and(|new| {
                fs::read(self.dir.join("instances")).is_ok_and(|known| {
                    hash::matches(&known, &old.instances) && metadata::keeps_instances(&known, new)
                })
            })
    }

    // The map includes the numbers in the metadata being announced.
    fn publish_map(&self) -> Option<String> {
        let new = |name: &str| self.proof.with_extension(name);
        let content = items::check(&new("map"))?;
        for name in ["numbers", "map"] {
            fs::rename(new(name), self.dir.join(name)).ok()?;
        }
        items::announce(&self.dir, &self.meta, &content, self.check)?;
        Some(content)
    }

    // Called exactly before the artifact notification reaches Cargo. Never
    // change .rmeta in place: rustc hardlinks it to its incremental cache.
    pub(crate) fn publish(&mut self) {
        if self.redirect && restore(&self.meta.with_extension("rmeta.forge"), &self.meta).is_err() {
            return;
        }
        let Ok(meta) = fs::read(&self.meta) else {
            return;
        };
        if self.tracked {
            let map = self.publish_map();
            if map.is_none() {
                ineligible(self.ctx, self.inv.crate_name, "no item map");
            }
            self.proposed = self.archive(&meta).map(|(mut new, svh)| {
                new.new_instances = None;
                if let Some(map) = map {
                    new.generation.clone_from(&map);
                    new.map = Some(map);
                }
                (new, svh)
            });
        } else if let Some(old) = &self.previous
            && let Output::Library(prev) = &old.output
            && let Some((mut new, svh)) = self.archive(&meta)
        {
            let kept = self.keeps_instances(prev, &new);
            let same = kept && prev.interface == new.interface;
            if same {
                new.generation.clone_from(&prev.generation);
            }
            let verified = self.verify_session.is_some()
                && metadata::same_when_fresh(&prev.interface, &new.interface);
            if env::var_os("FORGE_VERBOSE").is_some() && !self.unchanged && !same {
                let mut parts = metadata::PARTS
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| prev.interface[i] != new.interface[i])
                    .map(|(_, &name)| name)
                    .collect::<Vec<_>>();
                if !kept {
                    parts.push("shared generic instances");
                }
                if !(verified && kept) {
                    miss(
                        self.ctx,
                        self.inv.crate_name,
                        &format!("interface changed: {}", parts.join(", ")),
                    );
                }
            }
            if let Some(session) = self.verify_session {
                // rustc gets the fresh metadata. Given new instances, it
                // would leave copies out of objects which rightly have them.
                if prev.instances == new.instances && (self.unchanged || verified) {
                    new.candidate = Some((session.to_owned(), prev.identity(&old.config)));
                } else if kept && (self.unchanged || verified) {
                    miss(
                        self.ctx,
                        self.inv.crate_name,
                        "cannot verify dependents: new shared generic instances",
                    );
                }
            } else if same
                && prev.metadata != new.metadata
                && let Ok(saved) = fs::read(self.dir.join("meta"))
                && hash::matches(&saved, &prev.metadata)
                && restore(&self.dir.join("meta"), &self.meta).is_ok()
            {
                new.metadata.clone_from(&prev.metadata);
                new.instances.clone_from(&prev.instances);
                new.new_instances = None;
                self.retained = true;
            } else if same {
                miss(
                    self.ctx,
                    self.inv.crate_name,
                    if prev.metadata == new.metadata {
                        "metadata already identical"
                    } else {
                        "ineligible: cannot restore saved metadata"
                    },
                );
            }
            new.outdated &= !same || prev.metadata != new.metadata;
            self.proposed = Some((new, svh));
        }
        // A pipelined consumer needs the sidecars of the *announced*
        // metadata. Never give these local artifacts a shared-store ID.
        let id = stamp(&self.meta);
        wrapper::write_macro_records(self.inv, &self.meta, id.as_deref());
        let Some(path) = pending(self.ctx, &self.meta) else {
            return;
        };
        let Some(id) = meta_stamp(&self.meta, self.check) else {
            return;
        };
        let cold;
        let archive = if let Some((new, _)) = &self.proposed {
            new
        } else {
            let Some(fresh) = self.fresh(&meta) else {
                return;
            };
            cold = fresh;
            &cold
        };
        announce(&path, &id, archive, &self.config);
    }

    fn verify(&self, old: &State, state: &State, stdout: &[u8]) -> io::Result<()> {
        let what = match (&old.output, &state.output) {
            (Output::Library(a), Output::Library(b)) if self.tracked => {
                let same_objects = self.check || {
                    let objects = object_hashes(&fs::read(self.meta.with_extension("rlib"))?);
                    let previous = object_hashes(&fs::read(self.dir.join("lib"))?);
                    objects.is_some() && previous == objects
                };
                let generated = metadata::generated(&fs::read(&self.meta)?);
                let mut saved = fs::read(self.dir.join("meta"))?;
                let translated = self.uses.as_ref().is_none_or(|(_, changes)| {
                    metadata::renumber(&mut saved, &changes.numbers).is_some()
                });
                if !same_objects {
                    Some("object contents")
                } else if a.map.is_none() || a.map != b.map {
                    Some("item map")
                } else if !translated
                    || generated.is_none()
                    || generated != metadata::generated(&saved)
                {
                    Some("metadata")
                } else {
                    None
                }
            }
            (Output::Library(a), Output::Library(b)) => {
                let objects = object_hashes(&fs::read(self.meta.with_extension("rlib"))?);
                let previous = object_hashes(&fs::read(self.dir.join("lib"))?);
                if objects.is_none() || previous != objects {
                    Some("object contents")
                } else if !metadata::same_when_fresh(&a.interface, &b.interface)
                    || !self.keeps_instances(a, b)
                {
                    Some("metadata")
                } else {
                    None
                }
            }
            (Output::Executable(_), Output::Executable(plan)) => (self.verify_link.is_none()
                || plan.digest() != self.verify_link)
                .then_some("object contents or link command"),
            _ => Some("output types"),
        };
        let what = what
            .or_else(|| (old.expansions != state.expansions).then_some("macro expansions"))
            .or_else(|| (old.depinfo != state.depinfo).then_some("dep-info"))
            .or_else(|| {
                (old.stderr != state.stderr || !stdout.is_empty()).then_some("diagnostics")
            });
        if let Some(what) = what {
            // Given a new instance, rustc leaves its own copy out of objects
            // which rightly have it.
            if let Some((old, _)) = &self.uses
                && let Some(new) = &state.new_uses
                && let lib = self.meta.with_extension("rlib")
                && let Some(undefined) = self.symbols(&lib, false, items::symbol)
                && items::takes_instances(old, new, &self.verify_symbols, &undefined)
            {
                let why = "new shared generic instances";
                wrapper::session_line(
                    self.ctx,
                    "relink: unverified",
                    self.inv.crate_name,
                    0,
                    0,
                    why,
                );
                return Ok(());
            }
            return Err(io::Error::other(format!(
                "verification failed: {what} differ"
            )));
        }
        wrapper::session_line(self.ctx, "relink: verified", self.inv.crate_name, 0, 0, "");
        Ok(())
    }

    /// The symbols that the objects, those in `archive` unless this is a
    /// binary, define or look for elsewhere.
    fn symbols<T: Ord>(&self, archive: &Path, defined: bool, of: fn(&[u8]) -> T) -> Option<Vec<T>> {
        let mut out = Vec::new();
        if self.check {
            return Some(out);
        }
        if self.binary {
            for entry in fs::read_dir(self.dir.join("objects")).ok()? {
                let path = entry.ok()?.path();
                if path.extension().is_some_and(|ext| ext == "o") {
                    items::symbols(&fs::read(path).ok()?, defined, of, &mut out)?;
                }
            }
        } else {
            let archive = fs::read(archive).ok()?;
            for member in object::read::archive::ArchiveFile::parse(&*archive)
                .ok()?
                .members()
            {
                let member = member.ok()?;
                if member.name().ends_with(b".o") {
                    items::symbols(member.data(&*archive).ok()?, defined, of, &mut out)?;
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    fn capture_uses(&self) -> Option<Vec<items::Use>> {
        let new = self.proof.with_extension("reads");
        let reads = fs::read(&new).ok()?;
        let undefined = self.symbols(&self.meta.with_extension("rlib"), false, items::name)?;
        let uses = items::capture(self.ctx, &reads, &undefined, self.check)?;
        fs::rename(new, self.dir.join("reads")).ok()?;
        Some(uses)
    }

    pub(crate) fn finish(
        &mut self,
        stderr: &[u8],
        stdout: &[u8],
        started: SystemTime,
        expansions: Result<BTreeSet<&'static str>, String>,
    ) -> io::Result<()> {
        let lib = self.meta.with_extension("rlib");
        if self.redirect {
            if !self.meta.exists() {
                return Err(io::Error::other("failed to publish metadata"));
            }
            let text = fs::read_to_string(&self.dep)?;
            let original = self.meta.to_string_lossy();
            wrapper::write_artifact_record(
                &self.dep,
                &text.replacen(&format!("{original}.forge:"), &format!("{original}:"), 1),
            )?;
        }
        let proposed = self.proposed.take();
        if self.retained {
            let Some((_, svh)) = &proposed else {
                unreachable!()
            };
            let mut file = fs::File::options().read(true).write(true).open(&lib)?;
            let stub = metadata::stub(&file, svh)
                .ok_or_else(|| io::Error::other("unexpected rlib metadata stub"))?;
            file.seek(SeekFrom::Start(stub))?;
            file.write_all(&fs::read(&self.meta)?[metadata::SVH])?;
            wrapper::session_line(
                self.ctx,
                "relink: retained",
                self.inv.crate_name,
                0,
                0,
                "metadata",
            );
        }
        if !self.binary && !self.check {
            wrapper::write_macro_records(self.inv, &lib, stamp(&lib).as_deref());
        }
        let capture = || {
            let depinfo = fs::read_to_string(&self.dep).map_err(|_| "unreadable dep-info")?;
            let inputs = source_key(&depinfo, started).ok_or("untracked or changing inputs")?;
            let output = if self.binary {
                Output::Executable(
                    link::Plan::capture(&self.dir, &self.dep.with_extension(""))
                        .ok_or("unsupported link command or inputs")?,
                )
            } else {
                for ext in store::IR_EXTENSIONS {
                    if self
                        .meta
                        .with_extension(ext)
                        .try_exists()
                        .map_err(|_| "cannot check LTO sidecars")?
                    {
                        return Err("LTO sidecars present");
                    }
                }
                let (new, svh) = proposed
                    .or_else(|| self.archive(&fs::read(&self.meta).ok()?))
                    .ok_or("no compiler interface proof")?;
                if !self.retained && !self.check {
                    let file = fs::File::open(lib).map_err(|_| "unreadable rlib")?;
                    metadata::stub(&file, &svh).ok_or("unexpected rlib metadata stub")?;
                }
                Output::Library(Box::new(new))
            };
            let stderr = std::str::from_utf8(stderr)
                .map_err(|_| "non-UTF-8 diagnostics")?
                .to_owned();
            let new_uses = if self.tracked {
                self.capture_uses()
            } else {
                None
            };
            if self.tracked && new_uses.is_none() {
                ineligible(self.ctx, self.inv.crate_name, "no record of what it uses");
            }
            let expansions = expansions.and_then(|known| {
                let digest = |krate: &str| match macros::inputs(krate, &depinfo, started) {
                    Some(digest) => Ok((krate.to_owned(), digest)),
                    None => Err(format!("unknown inputs of a macro: {krate}")),
                };
                known.into_iter().map(digest).collect()
            });
            let state = State {
                config: self.config.clone(),
                common: self.common.clone(),
                uses: None,
                new_uses,
                inputs,
                depinfo,
                stderr,
                expansions,
                output,
            };
            Ok(state)
        };
        let mut state = match capture() {
            Ok(state) => state,
            Err(reason) => {
                ineligible(self.ctx, self.inv.crate_name, reason);
                if self.unchanged {
                    return Err(io::Error::other("cannot verify previous outputs"));
                }
                return Ok(());
            }
        };
        if self.unchanged
            && let Some(old) = &self.previous
        {
            self.verify(old, &state, stdout)?;
        }
        if !stdout.is_empty() {
            ineligible(self.ctx, self.inv.crate_name, "unexpected rustc stdout");
        } else if let Output::Library(new) = &state.output
            && new.outdated
        {
            // Without a saved state, only the announcement says what
            // dependents can verify. The session directory goes with the build.
            self.keep_announcement = new.candidate.is_some();
            ineligible(self.ctx, self.inv.crate_name, "rustc kept older metadata");
        } else if state.save(&self.dir, &self.meta, true).is_none() {
            ineligible(self.ctx, self.inv.crate_name, "cannot save outputs");
        }
        Ok(())
    }
}

/// A workspace library that always runs rustc, such as an optimized one.
///
/// Its dependents read only its metadata, so identify it by those bytes and
/// its sources: incremental rustc can keep metadata with an old source hash.
/// By file time, each rebuild of it would also rebuild everything above it.
pub(crate) struct Opaque<'a> {
    ctx: &'a Ctx,
    meta: PathBuf,
    dep: PathBuf,
    dir: PathBuf,
    config: String,
    common: String,
    previous: Option<(PathBuf, State)>,
    // Expands no macro with hidden inputs.
    plain: bool,
}

impl Drop for Opaque<'_> {
    fn drop(&mut self) {
        if let Some(path) = pending(self.ctx, &self.meta) {
            let _ = fs::remove_file(path);
        }
    }
}

impl<'a> Opaque<'a> {
    pub(crate) fn begin(
        ctx: &'a Ctx,
        inv: &Invocation<'_>,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        sdkroot: Option<&str>,
    ) -> Option<Self> {
        if inv.is_test
            || !matches!(inv.crate_types.as_slice(), ["lib" | "rlib"])
            || !["link", "metadata", "dep-info"]
                .iter()
                .all(|kind| inv.emit.contains(kind))
        {
            return None;
        }
        let verify = env::var_os(VERIFY).and(ctx.session.as_deref());
        let key = configuration(ctx, inv, compiler, args, extra, sdkroot, verify).ok()?;
        let dir = directory(inv.out_dir)?;
        fs::create_dir_all(&dir).ok()?;
        let substituted = key.actual != key.candidate;
        let previous = verify.filter(|_| substituted).and_then(|session| {
            let old = State::load(&dir)?;
            (old.config == key.candidate).then(|| (session.to_owned(), old))
        });
        retire(&dir).ok()?;
        let stem = inv.output_stem();
        Some(Self {
            ctx,
            meta: inv.out_dir.join(format!("lib{stem}.rmeta")),
            dep: inv.out_dir.join(format!("{stem}.d")),
            dir,
            config: key.actual,
            common: key.common,
            previous,
            plain: !inv.loads_impure_macro().is_impure() && !inv.loads_manifest_reader(),
        })
    }

    fn state(&self, started: SystemTime) -> Option<State> {
        // rustc writes dep-info before it announces metadata.
        let depinfo = fs::read_to_string(&self.dep).ok()?;
        let inputs = source_key(&depinfo, started)?;
        let meta = fs::read(&self.meta).ok()?;
        let generated = metadata::generated(&meta)?;
        // Verification gives rustc fresh metadata of retained libraries, so
        // this one's metadata gets their new crate hashes, and new positions
        // if it re-exports their items. Would it have stayed what it was?
        let candidate = self.previous.as_ref().and_then(|(session, old)| {
            let Output::Library(lib) = &old.output else {
                return None;
            };
            (old.inputs == inputs && (self.plain || lib.generated == generated))
                .then(|| (session.clone(), lib.identity(&old.config)))
        });
        // Not its crate hash, nor those of the crates below it, which a
        // dependent that tracks items compares one by one.
        let mut tracked = Hasher::derive_key("forge relink opaque dependency v1");
        tracked.field(&self.common);
        tracked.field(&generated);
        tracked.field(&inputs);
        Some(State {
            config: self.config.clone(),
            common: self.common.clone(),
            uses: None,
            new_uses: None,
            depinfo,
            stderr: String::new(),
            expansions: Err("not relinked".into()),
            output: Output::Library(Box::new(Archive {
                metadata: hash::hex_of(&meta),
                generation: inputs.clone(),
                generated,
                tracked: Some(tracked.hex()),
                candidate,
                ..Archive::default()
            })),
            inputs,
        })
    }

    pub(crate) fn publish(&self, started: SystemTime) {
        if let Some(path) = pending(self.ctx, &self.meta)
            && let Some(id) = stamp(&self.meta)
            && let Some(State {
                output: Output::Library(archive),
                ..
            }) = self.state(started)
        {
            announce(&path, &id, &archive, &self.config);
        }
    }

    pub(crate) fn finish(&self, started: SystemTime) -> Option<()> {
        self.state(started)?.save(&self.dir, &self.meta, false)
    }
}

// After a failed build, neither may describe its outputs.
fn retire(dir: &Path) -> io::Result<()> {
    for name in ["state", "map.stamp"] {
        if let Err(error) = fs::remove_file(dir.join(name))
            && error.kind() != io::ErrorKind::NotFound
        {
            return Err(error);
        }
    }
    Ok(())
}

fn snapshot(src: &Path, dest: &Path) -> Option<String> {
    restore(src, dest).ok()?;
    stamp(dest)
}

fn restore(src: &Path, dest: &Path) -> io::Result<()> {
    let tmp = store::temp_sibling(dest);
    #[cfg(unix)]
    let copy = store::clone_or_copy(src, &tmp);
    #[cfg(not(unix))]
    let copy = store::copy_new(src, &tmp);
    let result = copy
        .and_then(|_| fs::File::open(&tmp)?.set_modified(SystemTime::now()))
        .and_then(|()| fs::rename(&tmp, dest));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
