//! Fast replay for a single, offline, compile-only unit test.
//!
//! A plan is an index in the user's private cache. Cargo supplies the unit,
//! inputs and dependencies. Its binary lives in the normal content store.
//! Only sibling worktrees at the same revision can share the index. Their
//! directory listings and input bytes are compared independently of Git.

use super::*;
mod leaf;
mod objects;
use crate::{front, inputs};
use leaf::Leaf;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::atomic::AtomicUsize;

const VERSION: &str = "forge test plan v1";
const INDEX: &str = "test-plans-v1";
const READ_BUFFER: usize = 128 << 10;
const MAX_THREADS: usize = 4;

thread_local! {
    static BUFFER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn eligible(args: &[String]) -> bool {
    if !matches!(args.first().map(String::as_str), Some("test" | "t"))
        || !args.iter().any(|a| a == "--no-run")
        || !args.iter().any(|a| matches!(a.as_str(), "--offline" | "--frozen"))
        || std::env::var_os(FORGE_FAST_NOOP_ENV).is_some() && Mode::from_env() != Mode::Enforce
        || std::env::var_os("FORGE_RELOCATE_WORKSPACE").is_some_and(|v| v == "0")
        || [
            "CARGO_BUILD_BUILD_DIR",
            "CARGO_BUILD_TARGET_DIR",
            "CARGO_BUILD_TARGET",
            "RUSTC_WORKSPACE_WRAPPER",
            "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "FORGE_DEV_DYLIB",
            "FORGE_ALLOW_UNTRUSTED_BACKEND",
            "FORGE_BUILD_STD",
            "FORGE_PGO_GEN",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
    {
        return false;
    }
    let mut args = args[1..].iter().map(String::as_str);
    let mut count = 0;
    while let Some(arg) = args.next() {
        match arg {
            "-q" | "--quiet" | "--offline" | "--locked" | "--frozen" | "--no-run" | "--no-llvm-fallback" => {}
            "--lib" => count += 1,
            "-p" | "--package" | "--bin" | "-j" | "--jobs" => {
                if args.next().is_none_or(|value| value.is_empty() || value.starts_with('-')) {
                    return false;
                }
                count += usize::from(arg == "--bin");
            }
            _ if arg.starts_with("-j") && arg[2..].parse::<usize>().is_ok() => {}
            _ => return false,
        }
    }
    count == 1
}

fn small_text(path: &Path) -> Option<String> {
    let bytes = read_capped(path, MAX_PTR_FILE_BYTES).ok()?;
    Some(std::str::from_utf8(&bytes).ok()?.trim_end().to_owned())
}

fn relative(p: &Path) -> bool {
    p.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Read Git's two-way worktree link, never a shared index or a branch name
/// as evidence of equal sources. Unknown layouts stay checkout-local.
fn repository(cwd: &Path) -> Option<(PathBuf, String)> {
    let dot = cwd.join(".git");
    let (dir, common) = if dot.is_dir() {
        (dot.clone(), dot)
    } else {
        let link = small_text(&dot)?;
        let dir = cwd.join(link.strip_prefix("gitdir: ")?).canonicalize().ok()?;
        let back = PathBuf::from(small_text(&dir.join("gitdir"))?);
        if back.canonicalize().ok()? != dot {
            return None;
        }
        let common = dir.join(small_text(&dir.join("commondir"))?).canonicalize().ok()?;
        if dir.parent()? != common.join("worktrees") {
            return None;
        }
        (dir, common)
    };
    let head = small_text(&dir.join("HEAD"))?;
    let revision = if let Some(name) = head.strip_prefix("ref: ") {
        if !relative(Path::new(name)) || !name.starts_with("refs/") {
            return None;
        }
        small_text(&common.join(name))?
    } else {
        head
    };
    (matches!(revision.len(), 40 | 64) && revision.bytes().all(|c| c.is_ascii_hexdigit())).then_some((common, revision))
}

fn index(inv: &EligibleInvocation) -> Option<(PathBuf, PathBuf)> {
    let cwd = &inv.cwd;
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| cwd.join("target"), |v| cwd.join(v));
    if cwd.starts_with(&target) || target.components().any(|c| c == Component::ParentDir) {
        return None;
    }
    if !is_identity_capable_fs(cwd) {
        return None;
    }
    let mut h = Hasher::derive_key(VERSION);
    h.field(inv.forge_exe_id.stamp_string());
    h.field(cwd.parent()?.as_os_str().as_bytes());
    if let Some((repo, rev)) = repository(cwd) {
        h.field(repo.as_os_str().as_bytes());
        h.field(rev);
    } else {
        if fs::symlink_metadata(cwd.join(".git")).is_ok() {
            return None;
        }
        h.field(cwd.as_os_str().as_bytes());
    }
    for arg in &inv.raw_argv {
        h.field(arg);
    }
    // CoreFoundation adds the last one to a process that did not inherit it,
    // between the search for a plan and its record.
    let env = std::env::vars_os().filter(|(k, v)| {
        k != "CARGO_TARGET_DIR" && !(k == "PWD" && Path::new(v) == cwd) && k != "__CF_USER_TEXT_ENCODING"
    });
    h.field(compute_env_digest(env));
    let path = store::forge_home().join("cache").join(INDEX).join(h.hex());
    Some((path, target))
}

/// Run `work` on every item with at most `threads` threads. Results are in
/// no order. The first failure stops the others and fails the whole.
fn each<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> Option<R> + Sync) -> Option<Vec<R>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let run = || {
        let mut done = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) else { return Some(done) };
            match work(item) {
                Some(result) => done.push(result),
                None => failed.store(true, Ordering::Relaxed),
            }
        }
        None
    };
    std::thread::scope(|s| {
        let helpers: Vec<_> = (1..items.len().min(threads)).map(|_| s.spawn(run)).collect();
        let mut all = run();
        for helper in helpers {
            let part = helper.join().ok().flatten();
            all = all.zip(part).map(|(mut all, part)| {
                all.extend(part);
                all
            });
        }
        all
    })
}

#[derive(Clone)]
struct Input {
    path: PathBuf,
    hash: [u8; 32],
    /// What the entry was. Only the order of the probes depends on it.
    dir: bool,
}

/// The digest of a regular file, with one open and one read for a file that
/// fits the caller's buffer. The outer `None` leaves any other kind of entry
/// to the caller, a symbolic link included. The length and both timestamps
/// must hold from the first byte to the last, for this descriptor and for
/// whatever the path names by then.
fn plain_file(path: &Path, before: Option<SystemTime>, buf: &mut Vec<u8>) -> Option<Option<[u8; 32]>> {
    let opened = File::options().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path);
    let mut file = match opened {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Some(Some([0; 32])),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return None,
        Err(_) => return Some(None),
    };
    let Ok(md) = file.metadata() else { return Some(None) };
    if !md.is_file() {
        return None;
    }
    let mut digest = || {
        let id = FileIdentity::from_metadata(&md)?;
        if before.is_some_and(|at| !id.settled(at)) {
            return None;
        }
        buf.resize(READ_BUFFER, 0);
        let mut hasher = blake3::Hasher::new();
        let mut left = md.len();
        while left != 0 {
            let n = match file.read(buf) {
                Ok(0) => return None,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            };
            left = left.checked_sub(n as u64)?;
            hasher.update(&buf[..n]);
        }
        (FileIdentity::from_path(path)? == id).then(|| *hasher.finalize().as_bytes())
    };
    Some(digest())
}

/// Include the kind and name of each directory entry. Discover new bin
/// targets and workspace members without relying on directory timestamps.
fn content(root: &Path, rel: &Path, dir: bool, before: Option<SystemTime>, buf: &mut Vec<u8>) -> Option<[u8; 32]> {
    // Relative to the current directory when `root` is empty: the kernel
    // need not walk to the workspace again for each file.
    let mut path = root.join(rel);
    if path.as_os_str().is_empty() {
        path.push(".");
    }
    if !dir && let Some(file) = plain_file(&path, before, buf) {
        return file;
    }
    let md = match fs::symlink_metadata(&path) {
        Ok(md) => md,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Some([0; 32]),
        Err(_) => return None,
    };
    if md.is_symlink() && path.is_dir() {
        let root = if root.as_os_str().is_empty() { &std::env::current_dir().ok()? } else { root };
        let link = fs::read_link(&path).ok()?;
        let resolved = path.canonicalize().ok()?;
        if !relative(&link) || !resolved.starts_with(root) {
            return None;
        }
        let mut h = blake3::Hasher::new_derive_key("forge test plan directory alias v1");
        h.update(link.as_os_str().as_bytes());
        h.update(resolved.strip_prefix(root).ok()?.as_os_str().as_bytes());
        return Some(*h.finalize().as_bytes());
    }
    if md.is_file() {
        return plain_file(&path, before, buf)?;
    }
    if !md.is_dir() || before.is_some_and(|at| !store::settled(&md, at)) {
        return None;
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(path).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        if rel.as_os_str().is_empty() && (name == ".git" || name == "target") {
            continue;
        }
        let ft = entry.file_type().ok()?;
        names.push((name, ft.is_dir(), ft.is_symlink()));
        if names.len() > MAX_SEAL_ENTRIES {
            return None;
        }
    }
    names.sort_unstable();
    let mut h = blake3::Hasher::new_derive_key("forge test plan directory v1");
    for (name, dir, link) in names {
        h.update(name.as_bytes()).update(&[0, dir as u8, link as u8]);
    }
    Some(*h.finalize().as_bytes())
}

type Changes = Vec<(usize, [u8; 32])>;

/// Read every input again in the current directory, the checkout, and check
/// the identity of every dependency, on the same few threads. `None` if a
/// dependency moved or an input is unreadable, otherwise the inputs whose
/// contents differ from the plan's, in order.
fn changes(plan: &Plan, now: SystemTime) -> Option<Changes> {
    enum Batch<'a> {
        Contents(usize, &'a [Input]),
        Identities(&'a [WatchedEntry]),
    }
    let contents = plan.inputs.chunks(8).enumerate().map(|(i, part)| Batch::Contents(i * 8, part));
    let batches: Vec<_> = contents.chain(plan.seal.entries.chunks(64).map(Batch::Identities)).collect();
    // Starting a thread costs as much as reading a few small files, and the
    // kernel opens files hardly any faster for many threads than for a few.
    let threads = (plan.inputs.len() / 48 + 1).min(MAX_THREADS);
    let changed = each(&batches, threads, |batch| match batch {
        Batch::Identities(entries) => entries.iter().all(|entry| verify_one(entry, now)).then(Vec::new),
        Batch::Contents(first, inputs) => BUFFER.with_borrow_mut(|buf| {
            let mut changed = Vec::new();
            for (i, input) in inputs.iter().enumerate() {
                let hash = content(Path::new(""), &input.path, input.dir, None, buf).or_else(|| {
                    noop_trace(format!("unreadable test input {}", input.path.display()));
                    None
                })?;
                if hash != input.hash {
                    changed.push((first + i, hash));
                }
            }
            Some(changed)
        }),
    })?;
    let mut changed = changed.concat();
    changed.sort_unstable();
    Some(changed)
}

/// The wrapper sees Cargo's resolved paths, features, linker, remappings,
/// plugin and incremental settings. Keep only the actual argument vector
/// and a small set of compiler variables, never the caller's environment.
type CommandLine = (Vec<String>, BTreeMap<String, String>);

pub(crate) fn record_command(session: &Path, cmd: &std::process::Command) {
    if let Some(data) = capture_command(cmd) {
        let _ = write_file_atomic(&session.with_extension("test"), &data);
    }
}

fn capture_command(cmd: &std::process::Command) -> Option<Vec<u8>> {
    let args: Vec<_> = cmd.get_args().map(|arg| arg.to_str().map(str::to_owned)).collect::<Option<_>>()?;
    let mut env = BTreeMap::new();
    for (name, value) in std::env::vars_os() {
        let Some(k) = name.to_str() else { continue };
        if k.starts_with("CARGO_PKG_")
            || matches!(
                k,
                "CARGO_BIN_NAME"
                    | "CARGO_CRATE_NAME"
                    | "CARGO_MANIFEST_DIR"
                    | "CARGO_MANIFEST_PATH"
                    | "CARGO_PRIMARY_PACKAGE"
                    | "CARGO"
                    | "OUT_DIR"
                    | "__FORGE_HOST"
                    | "__FORGE_UNWIND"
                    | "FORGE_LAZY_LIBS"
                    | "SDKROOT"
                    | "MACOSX_DEPLOYMENT_TARGET"
                    | "DEVELOPER_DIR"
                    | "DYLD_FALLBACK_LIBRARY_PATH"
                    | "LD_LIBRARY_PATH"
            )
        {
            env.insert(k.to_owned(), value.into_string().ok()?);
        }
    }
    for (name, value) in cmd.get_envs() {
        if let Some("RUSTC_BOOTSTRAP" | "SDKROOT") = name.to_str() {
            env.insert(name.to_str()?.to_owned(), value?.to_str()?.to_owned());
        }
    }
    serde_json::to_vec(&(args, env)).ok()
}

struct Plan {
    seal: NoopSeal,
    target: PathBuf,
    store: PathBuf,
    source: PathBuf,
    binary: store::Output,
    objects: Vec<(String, [u8; 32])>,
    portable: bool,
    output_id: FileIdentity,
    inputs: Vec<Input>,
    fingerprint: PathBuf,
    /// A serialized [`Leaf`], only read for an edit. Empty without one.
    leaf: Vec<u8>,
}

impl Plan {
    fn encode(&self) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        encode_bytes(&self.seal.encode()?, &mut bytes)?;
        encode_path(&self.target, &mut bytes)?;
        encode_path(&self.store, &mut bytes)?;
        encode_path(&self.source, &mut bytes)?;
        encode_str(&self.binary.rel, &mut bytes)?;
        encode_str(&self.binary.sha, &mut bytes)?;
        bytes.extend(self.binary.size.to_le_bytes());
        bytes.push(self.portable as u8);
        encode_identity(&self.output_id, &mut bytes);
        bytes.extend(u32::try_from(self.objects.len()).ok()?.to_le_bytes());
        for (name, digest) in &self.objects {
            encode_str(name, &mut bytes)?;
            bytes.extend(digest);
        }
        bytes.extend(u32::try_from(self.inputs.len()).ok()?.to_le_bytes());
        for input in &self.inputs {
            encode_path(&input.path, &mut bytes)?;
            bytes.extend(input.hash);
            bytes.push(input.dir as u8);
        }
        encode_path(&self.fingerprint, &mut bytes)?;
        encode_bytes(&self.leaf, &mut bytes)?;
        let hash = blake3::hash(&bytes);
        bytes.extend(hash.as_bytes());
        Some(bytes)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let (body, checksum) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
        if blake3::hash(body).as_bytes() != checksum {
            return None;
        }
        let mut r = Reader::new(body);
        let seal = NoopSeal::decode(r.take_bytes()?)?;
        let target = r.take_path()?;
        let store = r.take_path()?;
        let source = r.take_path()?;
        let binary = store::Output { rel: r.take_string()?, sha: r.take_string()?, size: r.take_u64()?, exec: true };
        let portable = r.take_u8()? == 1;
        let output_id = r.take_identity()?;
        let count = r.take_u32()? as usize;
        if count > 1024 {
            return None;
        }
        let mut objects = Vec::with_capacity(count);
        for _ in 0..count {
            let name = r.take_string()?;
            if !relative(Path::new(&name)) || Path::new(&name).components().count() != 1 || !name.ends_with(".rcgu.o") {
                return None;
            }
            objects.push((name, r.take_32()?));
        }
        let rel = Path::new(&binary.rel);
        if !relative(rel)
            || !rel.starts_with("debug/build")
            || !relative(&source)
            || !target.is_absolute()
            || !store.is_absolute()
            || !store::valid_blob_id(&binary.sha)
        {
            return None;
        }
        let count = r.take_u32()? as usize;
        if count == 0 || count > MAX_SEAL_ENTRIES {
            return None;
        }
        let mut inputs = Vec::with_capacity(count);
        for _ in 0..count {
            let path = r.take_path()?;
            if !relative(&path) {
                return None;
            }
            inputs.push(Input { path, hash: r.take_32()?, dir: r.take_u8()? == 1 });
        }
        let fingerprint = r.take_path()?;
        if !relative(&fingerprint)
            || fingerprint.parent()? != rel.parent()?.parent()?.join("fingerprint")
            || !fingerprint.file_name()?.as_bytes().starts_with(b"test-")
        {
            return None;
        }
        let leaf = r.take_bytes()?.to_vec();
        r.is_eof().then_some(Self {
            seal,
            target,
            store,
            source,
            binary,
            inputs,
            fingerprint,
            leaf,
            portable,
            output_id,
            objects,
        })
    }
}

fn executable(inv: &EligibleInvocation, quiet: bool, source: &Path, dest: &Path) {
    if !inv.quiet && !quiet && !env_cargo_bool_true("CARGO_TERM_QUIET") {
        let path = dest.strip_prefix(&inv.cwd).unwrap_or(dest);
        let _ = writeln!(io::stderr(), "  Executable unittests {} ({})", source.display(), path.display());
    }
}

pub(crate) fn finish(ctx: &SealContext<'_>, session: Option<&Path>) {
    if !ctx.cargo_success {
        return;
    }
    let inv = &ctx.state.inv;
    let mut tests = ctx.capture.artifacts.iter().filter(|a| a.profile_test && a.executable.is_some());
    let Some(test) = tests.next() else { return };
    let dest = test.executable.as_ref().unwrap();
    let source = test.source.strip_prefix(&inv.cwd).unwrap_or(&test.source);
    executable(inv, false, source, dest);
    let mut more = false;
    for other in tests {
        more = true;
        executable(
            inv,
            false,
            other.source.strip_prefix(&inv.cwd).unwrap_or(&other.source),
            other.executable.as_ref().unwrap(),
        );
    }
    if more
        || test.fresh
        || ctx.capture.build_finished_success != Some(true)
        || ctx.capture.saw_compiler_message
        || ctx.stderr_truncated
        || ctx.plugin_path.is_none()
        || ctx.ws_root != Some(inv.cwd.as_path())
        || !ctx.targets.is_empty()
        || ctx.session_log.lines().any(|l| l.starts_with("llvm") || l.starts_with("fallback"))
        || String::from_utf8_lossy(ctx.captured_stderr).contains("warning:")
    {
        noop_trace("skip test plan: unsupported Cargo result");
        return;
    }
    // On Linux, `FileIdentity::settled` enforces a 20 ms margin for coarse
    // kernel filesystem timestamps. Wait briefly after Cargo writes outputs
    // so freshly compiled target artifacts settle before snapshotting the plan
    // (and are already settled for an immediate replay).
    if cfg!(target_os = "linux") {
        std::thread::sleep(Duration::from_millis(25));
    }
    match build_seal(ctx) {
        Ok(seal) => {
            if publish(ctx, seal, test, source, dest, session).is_none() {
                noop_trace("skip test plan: unverified inputs or outputs");
            }
        }
        Err(why) => noop_trace(format!("skip test plan: {why}")),
    }
}

fn publish(
    ctx: &SealContext<'_>,
    mut seal: NoopSeal,
    test: &CapturedArtifact,
    source: &Path,
    dest: &Path,
    session: Option<&Path>,
) -> Option<()> {
    let inv = &ctx.state.inv;
    let (path, target) = index(inv)?;
    if ctx.build_dir? != target
        || !relative(source)
        || seal.lock_paths.is_empty()
        || !is_identity_capable_fs(&target)
        || front::trusted_dir(&target).ok()? != target
    {
        return None;
    }
    let _locks = try_lock_cargo_locks(&seal.lock_paths).or_else(|| {
        noop_trace("could not lock test profile");
        None
    })?;
    let rel = dest.strip_prefix(&target).ok()?;
    if !relative(rel) || !rel.starts_with("debug/build") || !fs::symlink_metadata(dest).ok()?.is_file() {
        return None;
    }
    // The plan cannot restore separate debug files alongside the executable.
    #[cfg(target_os = "linux")]
    for entry in fs::read_dir(dest.parent()?).ok()? {
        let file = entry.ok()?.path();
        if matches!(file.extension().and_then(OsStr::to_str), Some("dwo" | "dwp")) {
            noop_trace(format!("skip test plan: split-debuginfo file {}", file.display()));
            return None;
        }
    }
    let fingerprint = dest.parent()?.parent()?.join("fingerprint").join(expected_fp_stem(test)?);
    if !seal.entries.iter().any(|entry| entry.path == fingerprint) {
        return None;
    }
    let mut inputs = Vec::new();
    let mut external = Vec::new();
    let mut buf = Vec::new();
    // Forge and Cargo may have written these during the build.
    let forge_home = store::forge_home();
    let written = |path: &Path| path.starts_with(&forge_home) || path.starts_with(ctx.store_root);
    for entry in seal.entries {
        if entry.path.starts_with(&target) {
            if entry.path != dest && entry.path != fingerprint {
                external.push(entry);
            }
        } else if let Ok(rel) = entry.path.strip_prefix(&inv.cwd) {
            let normalized;
            let rel = if relative(rel) {
                rel
            } else {
                // A path dependency commonly appears as ../sibling. Never
                // collapse .. across a symlink or outside the workspace.
                normalized = crate::normalized_path(&entry.path);
                if entry.path.canonicalize().ok().as_ref() != Some(&normalized) {
                    noop_trace(format!("ambiguous test input {}", entry.path.display()));
                    return None;
                }
                normalized.strip_prefix(&inv.cwd).ok()?
            };
            let hash = content(&inv.cwd, rel, false, Some(ctx.run_started), &mut buf).or_else(|| {
                noop_trace(format!("unsettled test input {}", entry.path.display()));
                None
            })?;
            inputs.push(Input { path: rel.to_owned(), hash, dir: inv.cwd.join(rel).is_dir() });
        } else {
            // Keep the entire external entry, including any digest. A change
            // since the start may have come after the compiler read the file
            // and would pass for what the executable contains.
            let settled = match entry.expect {
                EntryExpect::Absent => true,
                EntryExpect::Present(id)
                | EntryExpect::PresentUplift(id)
                | EntryExpect::PresentDir(id)
                | EntryExpect::PresentHashed(id, _) => id.settled(ctx.run_started),
            };
            if !settled && !written(&entry.path) {
                noop_trace(format!("test dependency changed during the build: {}", entry.path.display()));
                return None;
            }
            external.push(entry);
        }
    }
    inputs.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    inputs.dedup_by(|a, b| a.path == b.path && a.hash == b.hash);
    if !inputs.iter().any(|input| input.path == source) {
        noop_trace("test source absent from Cargo dep-info");
        return None;
    }
    seal.entries = external;
    seal.profile_name = "test".into();
    let objects = objects::capture(dest)?;
    let output_id = FileIdentity::from_path(dest)?;
    let bytes = read_capped(dest, 64 << 20).ok()?;
    // A sibling gets only the executable. Cargo must supply its shared
    // libraries there, even when the ELF names them only by soname.
    let local_reason = if cfg!(target_os = "linux")
        && ctx.capture.artifacts.iter().any(|art| {
            !art.target_kinds.iter().any(|kind| kind == "proc-macro")
                && art.filenames.iter().any(|file| file.extension() == Some(OsStr::new("so")))
        })
    {
        Some("shared library in the target directory")
    } else {
        checkout_local_reason(&bytes, &inv.cwd, &target, &dest.with_extension("d"))
    };
    let binary = store::Output {
        rel: rel.to_str()?.to_owned(),
        sha: blake3::hash(&bytes).to_hex().to_string(),
        size: bytes.len() as u64,
        exec: true,
    };
    drop(bytes);
    if FileIdentity::from_path(dest)? != output_id {
        return None;
    }
    let store = store::Store::new(ctx.store_root);
    store.ingest_file(dest, &binary.sha).ok()?;
    let fingerprint = fingerprint.strip_prefix(&target).ok()?.to_owned();
    let captured = session.and_then(|s| Leaf::capture(ctx, test, s)).and_then(|(leaf, movable)| Some((leaf.write()?, movable)));
    let (leaf, movable) = captured.unwrap_or_default();
    // A replay compares the plan's name with its resolved path.
    store::create_private_dir_all(path.parent()?).ok()?;
    let path = front::trusted_dir(path.parent()?).ok()?.join(path.file_name()?);
    seal.seal_path = path.clone();
    let local_reason = if leaf.is_empty() {
        Some("no compiler command for direct test edits")
    } else if !movable {
        Some("checkout-specific build script")
    } else {
        local_reason
    };
    if let Some(reason) = local_reason {
        noop_trace(format!("test executable stays checkout-local: {reason}"));
    }
    let plan = Plan {
        seal,
        target,
        store: ctx.store_root.to_owned(),
        source: source.to_owned(),
        binary,
        inputs,
        fingerprint,
        leaf,
        portable: local_reason.is_none(),
        output_id,
        objects,
    };
    write_file_atomic(&path, &plan.encode()?).ok()?;
    forget_old_plans(path.parent()?);
    noop_trace(format!("recorded test plan for {} ({} inputs)", source.display(), plan.inputs.len()));
    Some(())
}

/// A replay refuses a plan after [`SEAL_TTL`], and what was noted beside it
/// is only a shortcut. Remove both, each time a build adds a plan.
fn forget_old_plans(dir: &Path) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let old = |md: fs::Metadata| md.is_file() && md.modified().is_ok_and(|at| at.elapsed().is_ok_and(|age| age > SEAL_TTL));
        if entry.metadata().is_ok_and(old) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn ensure_dir(dir: &Path) -> Option<()> {
    match fs::symlink_metadata(dir) {
        Ok(md) if md.is_dir() => Some(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let ancestor = dir.parent()?;
            ensure_dir(ancestor)?;
            if ancestor.canonicalize().ok()? != ancestor {
                return None;
            }
            match fs::create_dir(dir) {
                Ok(()) => Some(()),
                Err(_) if fs::symlink_metadata(dir).ok()?.is_dir() => Some(()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Only Cargo can certify a unit as fresh. Clear its success marker
/// before replacing an executable independently of Cargo. A crash or
/// a subsequent ordinary Cargo command will rebuild exactly this unit.
fn invalidate(target: &Path, fingerprint: &Path) -> Option<()> {
    let path = target.join(fingerprint);
    if let Err(e) = fs::symlink_metadata(&path) {
        return (e.kind() == io::ErrorKind::NotFound).then_some(());
    }
    if path.parent()?.canonicalize().ok()? != path.parent()? || !fs::symlink_metadata(&path).ok()?.is_file() {
        return None;
    }
    fs::remove_file(path).ok()
}

fn lock_profile(target: &Path) -> Option<LockGuard> {
    if fs::symlink_metadata(target).is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
        ensure_dir(target)?;
        fs::write(target.join("CACHEDIR.TAG"), crate::worktree::CACHEDIR_TAG).ok()?;
    }
    let dir = target.join("debug");
    ensure_dir(&dir)?;
    if front::trusted_dir(&dir).ok()? != dir {
        return None;
    }
    let mut files = Vec::new();
    for name in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
        let f = File::options()
            .read(true)
            .write(true)
            .truncate(false)
            .create(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(dir.join(name))
            .ok()?;
        if !f.metadata().ok()?.is_file() {
            return None;
        }
        f.try_lock().ok()?;
        files.push(f);
    }
    Some(LockGuard(files))
}

/// Capture the identity *around* the digest. A local receipt is only a
/// shortcut for immutable bytes on filesystems where ctime is reliable.
/// The content-addressed store remains the authority for restoration.
fn receipt(plan: &Plan, dest: &Path) -> PathBuf {
    let path = crate::hash::hex_of(dest.as_os_str().as_bytes());
    plan.seal.seal_path.with_extension(path)
}

/// A single, checkout-local receipt covers the latest edit. The base
/// executable always remains available in the store for a revert. Binding
/// this to the complete plan checksum prevents a different resolution or
/// a newly compiled dependency from reusing an old edit.
fn edit_key(plan_id: &[u8], cwd: &Path, changed: &[(usize, [u8; 32])]) -> String {
    let mut h = crate::hash::Hasher::derive_key("forge test edit v1");
    h.field(plan_id);
    h.field(cwd.as_os_str().as_bytes());
    for (i, hash) in changed {
        h.field(i.to_le_bytes());
        h.field(hash);
    }
    h.hex()
}

fn receipt_matches(plan: &Plan, dest: &Path, key: &str, id: FileIdentity) -> bool {
    let Ok(file) = store::open_regular(&receipt(plan, dest)) else { return false };
    let mut data = Vec::new();
    file.take(256).read_to_end(&mut data).is_ok()
        && data.strip_prefix(key.as_bytes()).and_then(|b| Reader::new(b).take_identity()) == Some(id)
}

fn current_edit(plan: &Plan, dest: &Path, key: &str, now: SystemTime) -> bool {
    fs::symlink_metadata(dest).is_ok_and(|md| {
        md.is_file()
            && md.mode() & 0o111 != 0
            && FileIdentity::from_metadata(&md)
                .is_some_and(|id| id.settled(now) && receipt_matches(plan, dest, key, id))
    })
}

fn note_output(plan: &Plan, dest: &Path, key: &str, id: &FileIdentity) {
    let mut bytes = key.as_bytes().to_vec();
    encode_identity(id, &mut bytes);
    let _ = write_file_atomic(&receipt(plan, dest), &bytes);
}

fn present(plan: &Plan, dest: &Path, now: SystemTime) -> Option<bool> {
    let md = match fs::symlink_metadata(dest) {
        Ok(md) => md,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Some(false),
        Err(_) => return None,
    };
    if !md.is_file() || md.mode() & 0o111 == 0 || md.len() != plan.binary.size {
        return Some(false);
    }
    let id = FileIdentity::from_metadata(&md)?;
    if id.settled(now) {
        if id == plan.output_id {
            return Some(true);
        }
        if receipt_matches(plan, dest, &plan.binary.sha, id) {
            return Some(true);
        }
    }
    if inputs::digest(dest)?.to_hex().as_str() == plan.binary.sha {
        if id == FileIdentity::from_path(dest)? {
            note_output(plan, dest, &plan.binary.sha, &id);
            return Some(true);
        }
        return None;
    }
    Some(false)
}

/// Remapping debug paths cannot remove an env! reference or a path
/// constructed by a proc macro. Keep such outputs checkout-local.
fn checkout_local_reason(data: &[u8], cwd: &Path, target: &Path, dep: &Path) -> Option<&'static str> {
    if names_checkout(data, cwd, target) {
        return Some("executable contains a checkout path");
    }
    #[cfg(target_os = "linux")]
    if has_compressed_elf_sections(data) {
        return Some("compressed or unreadable ELF sections");
    }
    let Ok(data) = read_capped(dep, MAX_SEAL_FILE_BYTES) else { return Some("unreadable test dep-info") };
    let Ok(text) = std::str::from_utf8(&data) else { return Some("non-UTF-8 test dep-info") };
    let (_, env) = crate::wrapper::parse_depinfo(text);
    env.iter().any(|(name, _)| depends_on_checkout(name)).then_some("checkout-specific environment dependency")
}

/// On Linux, compressed ELF debug sections (`SHF_COMPRESSED` / `.zdebug_*`) can
/// conceal unremapped checkout paths from raw byte scanning. Fail closed so
/// such executables stay checkout-local.
#[cfg(target_os = "linux")]
fn has_compressed_elf_sections(data: &[u8]) -> bool {
    use object::{Object as _, ObjectSection as _, SectionFlags, elf};
    let Ok(file) = object::File::parse(data) else {
        return true;
    };
    if file.format() != object::BinaryFormat::Elf {
        return true;
    }
    file.sections().any(|section| {
        matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_COMPRESSED) != 0)
            || section.name().is_ok_and(|name| name.starts_with(".zdebug_"))
    })
}

fn names_checkout(data: &[u8], cwd: &Path, target: &Path) -> bool {
    [cwd, target].into_iter().any(|root| memchr::memmem::find(data, root.as_os_str().as_bytes()).is_some())
}

fn depends_on_checkout(env: &str) -> bool {
    matches!(env, "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH" | "CARGO_TARGET_DIR" | "PWD" | "OUT_DIR")
}

pub(super) fn replay(inv: &EligibleInvocation) -> Option<()> {
    let (path, target) = index(inv)?;
    let path = front::trusted_plugin(&path).ok()?;
    let encoded = read_capped(&path, MAX_SEAL_FILE_BYTES).ok()?;
    let plan = Plan::decode(&encoded)?;
    let checksum = &encoded[encoded.len() - 32..];
    let seal = &plan.seal;
    let now = SystemTime::now();
    if !plan.portable && (seal.cwd != inv.cwd || target != plan.target)
        || seal.seal_path != path
        || seal.raw_argv != inv.raw_argv
        || seal.forge_exe_id != inv.forge_exe_id
        || now.duration_since(UNIX_EPOCH + Duration::from_secs(seal.created_unix_secs)).ok()? > SEAL_TTL
        || !verify_extra_env(&seal.extra_env_checks)
    {
        return None;
    }
    let _locks = lock_profile(&target)?;
    let changed = changes(&plan, now).or_else(|| {
        if noop_trace_enabled()
            && let Some(bad) = seal.entries.iter().find(|e| !verify_one(e, now))
        {
            noop_trace(format!("test dependency changed: {}", bad.path.display()));
        }
        None
    })?;
    let dest = target.join(&plan.binary.rel);
    let parent = dest.parent()?;
    ensure_dir(parent)?;
    if parent.canonicalize().ok()? != parent {
        return None;
    }
    let key = (!changed.is_empty())
        .then(|| edit_key(checksum, if plan.portable { Path::new("") } else { &inv.cwd }, &changed));
    if let Some(key) = &key {
        noop_trace(format!("{} changed test inputs", changed.len()));
        if current_edit(&plan, &dest, key, now) {
            noop_trace("verified previous test edit");
            emit_replay_output(inv, seal);
            executable(inv, seal.term_quiet, &plan.source, &dest);
            return Some(());
        }
        if Leaf::read(&plan.leaf)?.compile(&plan, inv, &target, &changed, &dest, key)? {
            note_output(&plan, &dest, key, &FileIdentity::from_path(&dest)?);
            emit_replay_output(inv, seal);
            executable(inv, seal.term_quiet, &plan.source, &dest);
            return Some(());
        }
    }
    let present = present(&plan, &dest, now)?;
    if !present {
        let store = store::Store::new(&plan.store);
        let stage = || {
            let policy = store::RestorePolicy::NoHardlink;
            store.stage_output_with_policy(&plan.binary, dest.clone(), &mut Vec::new(), policy, None).ok()
        };
        // A build script may print what no input shows: the branch, the name
        // of the checkout, the time. Cargo would have run it for this target
        // directory. Nothing is installed before it has given the values
        // that the executable contains. Only a plan which stays in its
        // checkout has no compiler command.
        let staged = if plan.leaf.is_empty() {
            stage()
        } else {
            Leaf::read(&plan.leaf)?.confirmed(&plan, inv, &dest, stage)
        }?;
        invalidate(&target, &plan.fingerprint)?;
        objects::restore(&plan, &dest)?;
        #[cfg(target_os = "macos")]
        objects::archives(&plan, &target, staged.path())?;
        let (_, _, identity) = staged.publish_with_identity().ok()?;
        let _ = objects::retire(&dest);
        if let Some(id) = identity {
            note_output(&plan, &dest, &plan.binary.sha, &id);
        }
    }
    if let Some(key) = key {
        note_output(&plan, &dest, &key, &FileIdentity::from_path(&dest)?);
    }
    noop_trace(if present { "verified test binary" } else { "restored test binary" });
    emit_replay_output(inv, seal);
    executable(inv, seal.term_quiet, &plan.source, &dest);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn read(root: &Path, rel: &str, dir: bool) -> Option<[u8; 32]> {
        content(root, Path::new(rel), dir, None, &mut Vec::new())
    }

    #[test]
    fn contents_do_not_depend_on_the_hint_and_follow_every_change() {
        let tmp = PrivateDir::new("content").unwrap();
        let root = tmp.path().canonicalize().unwrap();
        // Longer than one read, and of a length that ends inside a read.
        for len in [0, 1, READ_BUFFER, READ_BUFFER + 1, 3 * READ_BUFFER + 7] {
            let mut bytes = vec![b'a'; len];
            fs::write(root.join("file"), &bytes).unwrap();
            let before = *blake3::hash(&bytes).as_bytes();
            assert_eq!(read(&root, "file", false), Some(before));
            assert_eq!(read(&root, "file", true), Some(before));
            let Some(last) = bytes.last_mut() else { continue };
            // Only the last byte differs, with the same length and date.
            *last = b'b';
            let stamp = fs::metadata(root.join("file")).unwrap().modified().unwrap();
            fs::write(root.join("file"), &bytes).unwrap();
            File::options().write(true).open(root.join("file")).unwrap().set_modified(stamp).unwrap();
            assert_eq!(read(&root, "file", false), Some(*blake3::hash(&bytes).as_bytes()));
            assert_ne!(read(&root, "file", false), Some(before));
        }
        fs::create_dir(root.join("dir")).unwrap();
        let empty = read(&root, "dir", true).unwrap();
        assert_eq!(read(&root, "dir", false), Some(empty));
        fs::write(root.join("dir/new"), "").unwrap();
        assert_ne!(read(&root, "dir", true), Some(empty));
        assert_eq!(read(&root, "gone", false), Some([0; 32]));
        assert_eq!(read(&root, "gone", true), Some([0; 32]));
        // The current directory stands for the root of the checkout.
        let cwd = std::env::current_dir().unwrap();
        for (rel, dir) in [("", true), ("src", true), ("Cargo.toml", false)] {
            assert!(read(&cwd, rel, dir).is_some_and(|hash| hash != [0; 32]), "{rel}");
            assert_eq!(read(Path::new(""), rel, dir), read(&cwd, rel, dir), "{rel}");
        }
    }

    #[test]
    fn unusual_entries_are_never_read_as_files() {
        use std::os::unix::fs::symlink;
        let tmp = PrivateDir::new("entries").unwrap();
        let root = tmp.path().canonicalize().unwrap();
        fs::write(root.join("file"), "text").unwrap();
        fs::create_dir(root.join("dir")).unwrap();
        symlink("file", root.join("link")).unwrap();
        symlink("dir", root.join("alias")).unwrap();
        symlink("/", root.join("outside")).unwrap();
        // A FIFO without a writer must not block the open.
        let fifo = std::ffi::CString::new(root.join("fifo").as_os_str().as_bytes()).unwrap();
        // SAFETY: the path is a valid C string.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        for hint in [false, true] {
            assert_eq!(read(&root, "link", hint), None);
            assert_eq!(read(&root, "outside", hint), None);
            assert_eq!(read(&root, "fifo", hint), None);
            assert!(read(&root, "alias", hint).is_some());
            assert_ne!(read(&root, "alias", hint), read(&root, "dir", hint));
        }
    }

    #[test]
    fn expired_plans_are_removed_with_their_notes() {
        let tmp = PrivateDir::new("plans").unwrap();
        let old = SystemTime::now() - SEAL_TTL - Duration::from_secs(60);
        for (name, date) in [("old", old), ("old.edit", old), ("new", SystemTime::now())] {
            let file = File::create(tmp.path().join(name)).unwrap();
            file.set_modified(date).unwrap();
        }
        forget_old_plans(tmp.path());
        let left: Vec<_> = fs::read_dir(tmp.path()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left, ["new"]);
    }

    #[test]
    fn workers_visit_each_item_once_and_report_a_failure() {
        let items: Vec<usize> = (0..1000).collect();
        for threads in [1, 2, 4] {
            let mut all = each(&items, threads, |&i| Some(i)).unwrap();
            all.sort_unstable();
            assert_eq!(all, items);
            assert!(each(&items, threads, |&i| (i != 777).then_some(i)).is_none());
        }
        assert_eq!(each(&[] as &[usize], 4, |&i| Some(i)), Some(Vec::new()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn compressed_elf_section_detection_checks_flags_names_and_invalid_bytes() {
        use object::{Architecture, BinaryFormat, Endianness, SectionFlags, SectionKind, elf, write};

        let elf_with_section = |name: &[u8], flags: u32| {
            let mut file = write::Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let section = file.add_section(Vec::new(), name.to_vec(), SectionKind::Debug);
            file.section_mut(section).flags = SectionFlags::Elf { sh_flags: u64::from(flags) };
            file.append_section_data(section, b"debug data", 1);
            file.write().unwrap()
        };
        assert!(!has_compressed_elf_sections(&elf_with_section(b".debug_info", 0)));
        assert!(has_compressed_elf_sections(&elf_with_section(b".debug_info", elf::SHF_COMPRESSED)));
        assert!(has_compressed_elf_sections(&elf_with_section(b".zdebug_info", 0)));
        // Non-ELF / truncated bytes fail closed (`true`).
        assert!(has_compressed_elf_sections(b"not-an-elf"));
        assert!(has_compressed_elf_sections(b""));
    }
}
