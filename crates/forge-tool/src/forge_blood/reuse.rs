//! What `forge blood` keeps between builds: a Blood database that only ever
//! receives the objects of one Forge, one Blood and one Clang.
//!
//! Blood decides what an edit invalidates, from the sources, the packages,
//! the flags and the environment. Its answer is only as good as the native
//! compiler it sees, and it sees Forge's stand-in. So the directory's name
//! is the digest of everything behind that stand-in, and nothing Blood says
//! it reused is taken at its word:
//!
//! - `objects/<digest>` names every application object compiled here. One
//!   that reaches a link without its name there fails the link.
//! - `builds/<command>` holds the product of a `blood build`, by digest,
//!   with Blood's own receipt for it. The receipt is only in the database
//!   while that command runs: Blood cannot report a product of any other.
//! - `programs/<digest>/<name>` is what `blood run` starts. Blood retains a
//!   launcher, which finds its program by digest and gives it its own name.
//!
//! A build that cannot show where its result comes from starts over, first
//! without the retained product and then without anything. So does one that
//! Blood refuses while its database is not as the last build left it: Blood
//! repairs its caches, but not the part in [`CURSOR`]. The database waits aside
//! then, as the sources can be at fault as well. `space.rs` bounds what all
//! these directories take.
#[cfg(target_os = "macos")]
mod macho;
pub(super) mod unchanged;
use super::space;
use crate::file_lock::LockedFile;
use crate::hash::{self, Hasher};
use crate::ir_front_end::{env_var, program_digest, salt, write_object};
use crate::native_cache::{compiler_identity, ensure_alias};
use crate::store::{FileIdentity, Store, create_private_dir_all, valid_blob_id};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, DirEntryExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// Blood refuses the older of two builds in one database. As many commands
/// can run at once in one directory (a served application included) before
/// one has to do without.
pub(super) const SLOTS: usize = 8;
/// How long an unused directory stays.
pub(super) const UNUSED: Duration = Duration::from_secs(14 * 24 * 60 * 60);
/// The programs `blood run` can start again without a link.
const PROGRAMS: usize = 16;
/// The file of a directory that a build locks. It was last used when this
/// changed, and has its size (see `space.rs`).
pub(super) const LOCK: &str = "lock";
/// All that a build leaves in a directory, except for [`FILES`]. What relies
/// on the records goes before the records. Two are only there while [`REPLACED`]
/// is aside.
pub(super) const KEPT: [&str; 7] = [
    "db",
    "db.aside",
    "cache",
    "builds",
    "builds.aside",
    "programs",
    "objects",
];
/// The files there, for an eviction to remove. A build starts over without the
/// first one. The lock is the last one.
pub(super) const FILES: [&str; 5] = [
    super::cc::HELPER,
    super::cc::DRIVER,
    super::cc::RUNNER,
    super::cc::LINKER,
    LOCK,
];
/// Where the link job says what it linked, in the directory of the build.
const IMAGE: &str = "image";
/// Where a verified staticlib build records its published archive product.
const ARCHIVE: &str = "archive";
/// Where Blood keeps what an edit starts from. Only a build that applies an
/// edit writes here. Blood fails if it cannot read these files, and leaves
/// them as they are. An unchanged build does not even look at all of them.
const CURSOR: &str = "db/k2-cache/build/cursor";
/// The [`Files`] after the last build that could vouch for them. It shares the
/// fate of the database.
const SETTLED: &str = "db/settled";
/// Its name in the directory of a database, wherever that is.
const RECORD: &str = "settled";
/// What a build without the database puts aside, under these names with
/// [`ASIDE`]. The database is the first to go and the last to come back.
const REPLACED: [&str; 2] = ["builds", "db"];
const ASIDE: &str = "aside";
/// Track package settings missing from Blood's script key, verification
/// modes that disable reuse, and linker and library search paths. Never
/// retain even a digest of other variables, which may contain secrets.
const SCRIPT_ENV: [&str; 19] = [
    "BLOOD_CPU",
    "BLOOD_NATIVE_TARGET",
    "BLOOD_LD",
    "BLOOD_USE_MOLD",
    "BLOOD_NO_RELR",
    "BLOOD_EMIT_RELOCS",
    "BLOOD_KEEP_SYMS",
    "BLOOD_CODESIGN",
    "BLOOD_NO_LTO",
    "BLOOD_STD_SNAPSHOT",
    "BLOOD_MUSL_SYSROOT",
    "BLOOD_DEV_JIT",
    "BLOOD_DEV_STANDALONE",
    "BLOOD_DEV_PROVISION",
    "BLOOD_DEV_STRICT",
    "BLOOD_QUERY_V2_COLD",
    "BLOOD_VERIFY",
    "PATH",
    "LIBRARY_PATH",
];

/// Application objects of a link, as (symbol, digest, producer).
pub(super) type Members = Vec<(String, String, String)>;

/// All application definitions of each input object, keyed by its digest.
/// A prefixed staticlib combines these objects into a single prelink.o.
pub(super) type ShardSymbols = BTreeMap<String, Vec<String>>;

/// Files by name, as (metadata, digest). The metadata only saves reading a
/// file again: Blood's databases share one by hard links, and the time of its
/// last change is that of the last link.
type Files = BTreeMap<String, (String, String)>;

/// Blood's output file while it is still in staging.
#[derive(Serialize, Deserialize)]
struct Image {
    dir: PathBuf,
    dev: u64,
    ino: u64,
    #[cfg(target_os = "macos")]
    signed: Option<String>,
    mode: u32,
    digest: String,
    objects: Members,
}

#[derive(Serialize, Deserialize)]
struct Product {
    path: PathBuf,
    mode: u32,
    digest: String,
    objects: Members,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    archive_symbols: ShardSymbols,
}

impl Product {
    fn verified(self, seen: Option<&Path>, require_exec: bool) -> Option<Members> {
        verified_file_with(
            &self.path,
            &self.digest,
            seen,
            Some(self.mode),
            require_exec,
        )?;
        (!self.objects.is_empty()).then_some(self.objects)
    }
}

pub(super) struct State {
    dir: PathBuf,
    /// Of the native compiler, see [`compiler_identity`].
    compiler: String,
    /// `None` for `blood run`, whose launchers answer for themselves.
    command: Option<String>,
    /// Nothing here is from an earlier build.
    fresh: bool,
    lock: LockedFile,
}

/// A cold start reads both drivers and the native toolchain, often hundreds
/// of MB. Overlap those reads only when there cannot be a digest memo yet.
/// A warm build should pay for neither a worker nor a parallelism query.
fn fingerprints(job: &super::Job<'_>) -> Option<(String, String, String)> {
    let settings = || salt("forge store v2 blood state salt");
    let native = || compiler_identity(&job.clang);
    let driver = || program_digest(job.blood);
    let mut jobs = 1;
    if !crate::store::forge_home().join("cache").is_dir() {
        jobs = super::checks::workers();
    }
    if jobs <= 1 {
        return Some((native()?, settings()?, driver()?));
    }
    std::thread::scope(|scope| {
        // With two workers, pair the smaller driver with Clang. A third
        // can also prime the digest memo for the standard packs.
        let own = std::thread::Builder::new().spawn_scoped(scope, settings);
        let other = (jobs >= 3).then(|| std::thread::Builder::new().spawn_scoped(scope, native));
        let driver = driver()?;
        let compiler = match other {
            Some(Ok(worker)) => {
                let _ = unchanged::prime_standard(job);
                worker.join().ok()??
            }
            _ => native()?,
        };
        let settings = match own {
            Ok(worker) => worker.join().ok()??,
            Err(_) => settings()?,
        };
        Some((compiler, settings, driver))
    })
}

impl State {
    /// `None` whenever something could change behind Blood's back.
    pub(super) fn open(job: &super::Job<'_>) -> Option<State> {
        let blood = job.blood;
        let clang = &job.clang;
        let mode = job.mode;
        let embed = !job.opts.no_embed_ir;
        let run = job.run;
        let args = &job.opts.rest;
        // A reproduction archive is a requested linker side effect. Even
        // Blood's native receipts and script launchers would bypass it.
        if super::cc::opaque_env() || std::env::var_os("LLD_REPRODUCE").is_some() {
            return None;
        }
        // Anything can be behind a launcher that was asked for.
        if env_var("BLOOD_CC").is_some()
            && !clang
                .canonicalize()
                .ok()?
                .file_name()?
                .to_str()?
                .starts_with("clang")
        {
            return None;
        }
        let (compiler, settings, driver) = fingerprints(job)?;
        let mut h = Hasher::derive_key("forge store v2 blood state");
        h.field(settings);
        h.field(mode.name());
        h.field([
            u8::from(embed),
            u8::from(job.automatic),
            u8::from(job.emit == super::EmitKind::StaticLib),
        ]);
        // LLD writes this value to .comment. An empty override and an
        // absent override can produce different bytes.
        if let Some(version) = std::env::var_os("LLD_VERSION") {
            h.field("LLD_VERSION");
            h.field(version.as_encoded_bytes());
        }
        if super::cc::link_override(job) {
            h.field("native link override");
        }
        h.field(blood.as_os_str().as_encoded_bytes());
        h.field(driver);
        h.field(clang.as_os_str().as_encoded_bytes());
        h.field(&compiler);
        h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
        let key = h.hex();
        let key = &key[..32];
        let root = root()?;
        if run && !shebang_safe(&root.join(format!("{key}-0"))) {
            return None;
        }
        let command = (!run).then(|| {
            let mut h = Hasher::derive_key("forge store v2 blood command");
            for arg in args {
                h.field(arg);
            }
            h.hex()
        });
        let free = |lock: fn(&Path) -> Option<LockedFile>| {
            (0..SLOTS).find_map(|slot| {
                let dir = root.join(format!("{key}-{slot}"));
                Some((lock(&dir)?, dir))
            })
        };
        // An eviction can leave a later one only.
        let (lock, dir) = free(hold).or_else(|| free(claim))?;
        let _ = lock.set_modified(SystemTime::now());
        // An eviction that was killed can leave a part of a database, but not
        // this link. Blood refuses such a database, each time.
        let evicted = !dir.join(super::cc::HELPER).is_symlink();
        // Forge was killed while a database was aside, or on its way.
        if !evicted && aside(&dir, "db").exists() {
            if dir.join(SETTLED).exists() {
                drop_aside(&dir).ok()?;
            } else {
                bring_back(&dir).ok()?;
            }
        }
        let fresh = evicted || !dir.join("db").exists() && !dir.join("cache").exists();
        let state = State {
            dir,
            compiler,
            command,
            fresh,
            lock,
        };
        if fresh {
            let _ = space::make_room(&root);
            state.wipe().ok()?;
        }
        let exe = std::env::current_exe().ok()?;
        for name in [super::cc::HELPER, super::cc::RUNNER] {
            let link = state.dir.join(name);
            if !ensure_alias(&link, &exe, fresh) {
                // Forge moved.
                fs::remove_file(&link).ok()?;
                ensure_alias(&link, &exe, true).then_some(())?;
            }
        }
        Some(state)
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(super) fn compiler(&self) -> &str {
        &self.compiler
    }

    pub(super) fn is_fresh(&self) -> bool {
        self.fresh
    }

    /// Lets Blood hold the lock too: it goes on with this database if Forge
    /// is killed. Dropping the state still unlocks it for all, unless
    /// [`State::leave_lock`] was called.
    pub(super) fn share_lock(&self) -> RawFd {
        crate::scheduler::share_with_children(&self.lock);
        self.lock.as_raw_fd()
    }

    /// Compiler jobs of Blood can still be at work in this database. No other
    /// build gets it before the last of them ends, however this one goes on.
    pub(super) fn leave_lock(&self) {
        self.lock.leave_to_children();
    }

    /// Where Blood looks for a product it could keep.
    fn receipts(&self) -> PathBuf {
        receipts(&self.dir)
    }

    fn build(&self) -> PathBuf {
        self.dir
            .join("builds")
            .join(self.command.as_deref().unwrap_or("run"))
    }

    /// Blood's cache for scripts that are built with the current settings.
    fn script_cache(&self) -> PathBuf {
        let mut h = Hasher::derive_key("forge store v2 blood script settings");
        for name in SCRIPT_ENV {
            h.field(
                std::env::var_os(name)
                    .unwrap_or_default()
                    .as_encoded_bytes(),
            );
        }
        self.dir.join("cache").join(&h.hex()[..32])
    }

    /// Blood starts the launcher of a script without a look at it. Drops those
    /// in `cache` that are damaged, or whose program is gone.
    fn check_launchers(&self, cache: &Path) {
        let runner = self.dir.join(super::cc::RUNNER);
        for entry in ["blood/v1/run", "blood/run"]
            .into_iter()
            .filter_map(|sub| fs::read_dir(cache.join(sub)).ok())
            .flatten()
            .flatten()
        {
            let path = entry.path().join("bin");
            let text = match fs::read(&path) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                text => text.unwrap_or_default(),
            };
            let digest = program_of(&text).unwrap_or_default();
            if text != launcher(&runner, digest).as_bytes() {
                eprintln!(
                    "forge blood: dropped a damaged launcher at {}",
                    path.display()
                );
            } else if self.dir.join("programs").join(digest).is_dir() {
                continue;
            }
            let _ = fs::remove_file(path);
        }
    }

    /// Selects the database of `command`, with Blood's receipts for the
    /// products of the same command line and no other.
    pub(super) fn prepare(
        &self,
        command: &mut Command,
        script: bool,
        verified: bool,
        inputs: Option<&unchanged::Inputs>,
    ) -> io::Result<()> {
        if script {
            // Blood has no database option for a script, but finds the
            // binary of an unchanged one in its cache.
            let cache = self.script_cache();
            create_private_dir_all(&cache)?;
            self.check_launchers(&cache);
            command
                .env("BLOOD_CACHE_DIR", cache.join("blood"))
                .env("XDG_CACHE_HOME", cache);
            return Ok(());
        }
        command.arg("--db").arg(self.dir.join("db"));
        // An interrupted build left these.
        let live = self.receipts();
        remove(&live)?;
        // Withhold the native receipt on a failed check: a different
        // standard store slot can still contain the same files. A terminal
        // can pass the checks and still need Blood to print the report.
        let build = self.build();
        if self.command.is_none()
            || verified
            || (!inputs.is_some_and(|i| i.needs_link(&build))
                && self.product().is_some()
                && unchanged::absent(&build.join(unchanged::RECEIPT)))
        {
            rename_dir(&build.join("finished"), &live)?;
        }
        Ok(())
    }

    /// Blood is done. Keep its receipt with the product it is about.
    pub(super) fn settle(&self, scratch: &Path) -> io::Result<()> {
        let (live, build) = (self.receipts(), self.build());
        if self.command.is_some() {
            if let Ok(image) = fs::read(scratch.join(IMAGE)) {
                remove(&build)?;
                match serde_json::from_slice(&image).ok().and_then(published) {
                    Some(product) => write(&build.join("product"), &serde_json::to_vec(&product)?)?,
                    // Someone else's build may already have replaced it.
                    None => remove(&live)?,
                }
            } else if let Ok(archive) = fs::read(scratch.join(ARCHIVE)) {
                remove(&build)?;
                write(&build.join("product"), &archive)?;
            }
        }
        if live.is_dir() {
            create_private_dir_all(&build)?;
            remove(&build.join("finished"))?;
            // This build made it, see `prepare`: it is in no lower layer.
            fs::rename(live, build.join("finished"))?;
        }
        Ok(())
    }

    fn product(&self) -> Option<Product> {
        serde_json::from_slice(&fs::read(self.build().join("product")).ok()?).ok()
    }

    /// The objects of the product that Blood left in place, if it is still
    /// the one this command linked.
    pub(super) fn retained(&self) -> Option<Members> {
        self.product()?
            .verified(Some(&self.build().join("seen")), true)
    }

    /// The objects of a staticlib archive that Blood left in place, if the
    /// file at `out` still matches the recorded digest and mode.
    pub(super) fn retained_archive(&self, out: &Path) -> Option<Members> {
        let product = self.archive(out)?;
        product.verified(Some(&self.build().join("seen")), false)
    }

    fn archive(&self, out: &Path) -> Option<Product> {
        let product = self.product()?;
        (product.path == std::path::absolute(out).ok()?
            && product.objects.iter().all(|(_, digest, by)| {
                valid_blob_id(digest)
                    && product.archive_symbols.contains_key(digest)
                    && attested(&self.dir, digest).as_ref() == Some(by)
            }))
        .then_some(product)
    }

    /// Blood has replaced the output. Only the previous input attestations
    /// can carry over, and the new archive must account for each one used.
    pub(super) fn archive_inputs(&self, out: &Path) -> Option<(Members, ShardSymbols)> {
        let product = self.archive(out)?;
        Some((product.objects, product.archive_symbols))
    }

    /// Is the database another than the last build left? Damage shows here,
    /// and so does a build whose Forge was killed. Neither says that Blood
    /// cannot go on with it, and no build that succeeds shows that it can: Blood
    /// notices damage only where it reads.
    pub(super) fn is_doubtful(&self, inputs: Option<&unchanged::Inputs>) -> bool {
        if self.fresh {
            return false;
        }
        let known = self.settled();
        let now = self.cursor(&known, inputs);
        if now == known {
            return false;
        }
        if now.len() != known.len()
            || now
                .iter()
                .any(|(name, (_, digest))| known.get(name).is_none_or(|(_, prior)| digest != prior))
        {
            return true;
        }
        // Another database can hard-link the same backing pack. Cache
        // the refreshed stamps only after every name and digest matched.
        // A shortcut hit will not go through vouch.
        self.save_cursor(&now);
        false
    }

    /// Blood has failed. Has a file other contents than its metadata tell?
    /// One that is gone says nothing: now and then Blood moves on to new files.
    pub(super) fn is_damaged(&self) -> bool {
        let now = self.cursor(&Files::new(), None);
        self.settled().iter().any(|(name, (identity, digest))| {
            now.get(name)
                .is_some_and(|(same, found)| same == identity && found != digest)
        })
    }

    /// A build is over that found the database as the one before had left it,
    /// or made it. Nothing needs the one that is aside any more.
    pub(super) fn vouch(&self, inputs: Option<&unchanged::Inputs>) {
        let known = self.settled();
        let now = self.cursor(&known, inputs);
        if now != known {
            self.save_cursor(&now);
        }
        let _ = drop_aside(&self.dir);
    }

    fn save_cursor(&self, now: &Files) {
        if let Ok(text) = serde_json::to_vec(now) {
            // Without it the next build has a doubt, which alone does nothing.
            let _ = write(&self.dir.join(SETTLED), &text);
        }
    }

    /// Starts over without the database and the products it knows. The next
    /// step is [`State::vouch`] for the new ones or [`State::bring_back`].
    pub(super) fn set_aside(&mut self) -> io::Result<()> {
        self.fresh = true;
        // The size changes, whichever database stays.
        self.lock.set_len(0)?;
        for name in REPLACED.iter().rev() {
            rename_dir(&self.dir.join(name), &aside(&self.dir, name))?;
        }
        Ok(())
    }

    /// Puts back what was set aside, in the place of what came after it.
    pub(super) fn bring_back(&self) {
        // Or the next build does.
        let _ = bring_back(&self.dir);
    }

    fn settled(&self) -> Files {
        fs::read(self.dir.join(SETTLED))
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default()
    }

    /// The files in [`CURSOR`], with the digests in `known` for those that
    /// have the same metadata.
    fn cursor(&self, known: &Files, inputs: Option<&unchanged::Inputs>) -> Files {
        let file = |entry: fs::DirEntry| {
            let md = entry.metadata().ok().filter(fs::Metadata::is_file)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let id = FileIdentity::from_metadata(&md)?;
            let identity = format!("{id:?}");
            let digest = match known.get(&name) {
                Some((same, digest)) if *same == identity => digest.clone(),
                _ => inputs
                    .and_then(|i| i.pack_digest(id))
                    .or_else(|| contents(&mut File::open(entry.path()).ok()?))?,
            };
            Some((name, (identity, digest)))
        };
        fs::read_dir(self.dir.join(CURSOR))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(file)
            .collect()
    }

    /// Starts over without the product, or without anything.
    pub(super) fn forget(&mut self, all: bool) -> io::Result<()> {
        if !all {
            return remove(&self.build());
        }
        self.fresh = true;
        self.wipe()
    }

    fn wipe(&self) -> io::Result<()> {
        // The size it had.
        self.lock.set_len(0)?;
        for name in KEPT {
            remove(&self.dir.join(name))?;
        }
        Ok(())
    }

    /// The build is over: applies the limit, unless its state was measured a
    /// moment ago and no compiler job has run since.
    pub(super) fn leave(self) {
        let State { dir, lock, .. } = self;
        if !space::recent(&lock) {
            let bytes = space::measure(&dir);
            space::record(&lock, bytes);
            drop(lock);
            space::after_build(&dir, bytes);
        }
    }
}

fn aside(state: &Path, name: &str) -> PathBuf {
    state.join(name).with_extension(ASIDE)
}

fn bring_back(state: &Path) -> io::Result<()> {
    for name in REPLACED {
        let aside = aside(state, name);
        if aside.exists() {
            remove(&state.join(name))?;
            rename_dir(&aside, &state.join(name))?;
        }
    }
    Ok(())
}

fn drop_aside(state: &Path) -> io::Result<()> {
    REPLACED
        .iter()
        .try_for_each(|name| remove(&aside(state, name)))
}

/// Renames a directory, if there is one. overlayfs refuses that for one from a
/// lower layer, such as an earlier step of a container build (EXDEV), but gives
/// its files a second name. `from` goes once `to` has them all.
///
/// Forge can be killed in between. Of two databases, the one with [`RECORD`] is
/// complete, which [`State::open`] relies on: it comes last and goes first. The
/// other directories may lose files then, and Blood links again.
fn rename_dir(from: &Path, to: &Path) -> io::Result<()> {
    match fs::rename(from, to) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::CrossesDevices => {}
        done => return done,
    }
    let record = from.join(RECORD);
    let is_database = from.file_stem().is_some_and(|name| name == "db");
    if is_database {
        // An empty one says as little as none.
        File::options().create(true).append(true).open(&record)?;
    }
    fs::DirBuilder::new().mode(0o700).create(to)?;
    if let Err(e) = link_files(from, to) {
        let _ = remove(to);
        return Err(e);
    }
    if is_database {
        fs::remove_file(record)?;
    }
    remove(from)
}

fn link_files(from: &Path, to: &Path) -> io::Result<()> {
    let mut entries = fs::read_dir(from)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name() == RECORD);
    for entry in entries {
        let to = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            // Blood requires private run directories, also after a
            // cross-device recovery from a read-only lower layer.
            fs::DirBuilder::new().mode(0o700).create(&to)?;
            link_files(&entry.path(), &to)?;
        } else {
            fs::hard_link(entry.path(), to)?;
        }
    }
    Ok(())
}

fn receipts(state: &Path) -> PathBuf {
    state.join("db/k2-objects/finished")
}

pub(super) fn remove(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Keep the descriptor and the exact identity sampled before reading it.
/// A rename leaves the descriptor valid but changes what the caller gets.
struct Executable {
    file: File,
    identity: FileIdentity,
    mode: u32,
}

impl Executable {
    fn open(path: &Path, require_exec: bool) -> Option<Self> {
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
            .open(path)
            .ok()?;
        let md = file.metadata().ok()?;
        if !md.is_file() || (require_exec && md.mode() & 0o100 == 0) {
            return None;
        }
        Some(Self {
            file,
            identity: FileIdentity::from_metadata(&md)?,
            mode: md.mode(),
        })
    }

    fn still_named(&self, path: &Path) -> Option<()> {
        for md in [self.file.metadata().ok()?, fs::symlink_metadata(path).ok()?] {
            if md.mode() != self.mode || FileIdentity::from_metadata(&md)? != self.identity {
                return None;
            }
        }
        Some(())
    }
}

/// Open the verified executable file for its caller.
fn verified_file(
    path: &Path,
    digest: &str,
    seen: Option<&Path>,
    mode: Option<u32>,
) -> Option<Executable> {
    verified_file_with(path, digest, seen, mode, true)
}

/// Open the verified file for its caller. `seen` remembers the
/// metadata of a file that was read, like the shared memo of the compilers'
/// digests, which is small and not for the products of every edit.
fn verified_file_with(
    path: &Path,
    digest: &str,
    seen: Option<&Path>,
    mode: Option<u32>,
    require_exec: bool,
) -> Option<Executable> {
    let started = SystemTime::now();
    // Loss of execute permission leaves the digest intact. Reject it before
    // marking a run as started, while Blood can still rebuild the program.
    let mut image = Executable::open(path, require_exec)?;
    if mode.is_some_and(|expected| image.mode != expected) {
        return None;
    }
    let identity = image.identity;
    let seen = seen.filter(|_| identity.settled(started));
    let line = format!("{digest} {identity:?}");
    let known = seen.is_some_and(|path| fs::read_to_string(path).is_ok_and(|text| text == line));
    if !known && contents(&mut image.file)? != digest {
        return None;
    }
    image.still_named(path)?;
    if !known && let Some(seen) = seen {
        let _ = write(seen, line.as_bytes());
    }
    Some(image)
}

fn contents(file: &mut File) -> Option<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(file).ok()?;
    Some(hasher.finalize().to_hex().to_string())
}

fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    create_private_dir_all(path.parent().unwrap_or(path))?;
    write_object(path, bytes)
}

/// The directory of all states.
fn root() -> Option<PathBuf> {
    let store = std::path::absolute(Store::default_root()).ok()?;
    create_private_dir_all(&store.join("blood")).ok()?;
    find_root(&store).ok()?
}

/// The directory of all states in `store`, if there is one. Forge runs and
/// deletes what is in it: it must be private to this user, and no link.
pub(super) fn find_root(store: &Path) -> io::Result<Option<PathBuf>> {
    let root = std::path::absolute(store)?.join("blood");
    let md = match fs::symlink_metadata(&root) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        md => md?,
    };
    // SAFETY: only reads the identity of this process.
    let user = unsafe { libc::geteuid() };
    if !md.is_dir() || md.uid() != user || md.mode() & 0o077 != 0 {
        return Err(io::Error::other(format!(
            "{} is not a private directory of this user",
            root.display()
        )));
    }
    root.canonicalize().map(Some)
}

// Reserve room for a newline and terminator. Linux doubled its script
// buffer in 5.1. Unknown releases and other systems keep the short limit.
fn script_limit(release: &str) -> usize {
    let mut parts = release.split('.');
    let mut number = || parts.next().and_then(|s| s.parse::<u32>().ok());
    match (number(), number()) {
        (Some(major), Some(minor)) if (major, minor) >= (5, 1) => 254,
        _ => 126,
    }
}

/// The kernel splits a launcher line at whitespace. Count bytes, not
/// characters. The run interpreter and its argument are both longer
/// than their compiler counterparts, so this also bounds the CC script.
pub(super) fn shebang_safe(dir: &Path) -> bool {
    if !dir.is_absolute() || dir.to_str().is_none_or(|s| s.contains(char::is_whitespace)) {
        return false;
    }
    let bytes = launcher(&dir.join(super::cc::RUNNER), "").trim_end().len();
    bytes <= 126
        || (cfg!(target_os = "linux")
            && bytes <= 254
            && fs::read_to_string("/proc/sys/kernel/osrelease")
                .is_ok_and(|s| bytes <= script_limit(s.trim())))
}

pub(super) fn claim(dir: &Path) -> Option<LockedFile> {
    create_private_dir_all(dir).ok()?;
    hold(dir)
}

/// Locks the state `dir`, unless a build has it.
pub(super) fn hold(dir: &Path) -> Option<LockedFile> {
    if !fs::symlink_metadata(dir).ok()?.is_dir() {
        return None;
    }
    let path = dir.join(LOCK);
    let file = space::lock_options().open(&path).ok()?;
    file.try_lock().ok()?;
    let lock = LockedFile::exclusive(file).ok()?;
    // Evicted between the two calls.
    (fs::metadata(&path).ok()?.ino() == lock.metadata().ok()?.ino()).then_some(lock)
}

// ------------------------------------------------------------ compiler jobs

/// Records an object compiled in `state`, before Blood can keep it.
pub(super) fn attest(state: &Path, digest: &str, by: &str) -> io::Result<()> {
    write(&state.join("objects").join(digest), by.as_bytes())
}

pub(super) fn attested(state: &Path, digest: &str) -> Option<String> {
    fs::read_to_string(state.join("objects").join(digest)).ok()
}

/// Reports `object`, which nothing here vouches for. Blood compiles it
/// again if it was its own.
pub(super) fn reject(scratch: &Path, state: &Path, object: &Path, why: &str) -> io::Result<()> {
    if object
        .canonicalize()
        .is_ok_and(|path| path.starts_with(state))
    {
        fs::remove_file(object)?;
    }
    fs::write(scratch.join("stale"), why)
}

/// A link of `blood build` starts: no product of this database is current.
pub(super) fn relink(state: &Path) -> io::Result<()> {
    remove(&receipts(state))
}

/// Records a verified staticlib archive for [`State::settle`].
pub(super) fn record_archive(
    scratch: &Path,
    out: &Path,
    digest: &str,
    mode: u32,
    objects: &Members,
    archive_symbols: ShardSymbols,
) -> io::Result<()> {
    let product = Product {
        path: std::path::absolute(out)?,
        mode,
        digest: digest.to_owned(),
        objects: objects.clone(),
        archive_symbols,
    };
    fs::write(scratch.join(ARCHIVE), serde_json::to_vec(&product)?)
}

/// Blood renames `staged` to its output, whose name is not always among the
/// arguments. It stages in `<output directory>/.b2-link-*/`.
pub(super) fn linked(scratch: &Path, staged: &Path, objects: &Members) -> io::Result<()> {
    // Always replace the previous record, even when staging was unstable.
    // A null image makes settle discard both receipts.
    let image = staged_image(staged, objects);
    fs::write(scratch.join(IMAGE), serde_json::to_vec(&image)?)
}

fn staged_image(staged: &Path, objects: &Members) -> Option<Image> {
    let mut image = Executable::open(staged, true)?;
    #[cfg(not(target_os = "macos"))]
    let digest = contents(&mut image.file)?;
    #[cfg(target_os = "macos")]
    let (digest, signed) = {
        use std::io::Read;
        let mut bytes = Vec::new();
        image.file.read_to_end(&mut bytes).ok()?;
        let digest = hash::hex_of(&bytes);
        let signed = macho::signed_digest(&mut bytes, staged.file_name()?.as_encoded_bytes());
        (digest, signed)
    };
    image.still_named(staged)?;
    let staged = std::path::absolute(staged).ok()?;
    let stage = staged.ancestors().find(|dir| {
        dir.file_name()
            .is_some_and(|name| name.as_encoded_bytes().starts_with(b".b2-link-"))
    });
    // Without a directory to look in, the next build links again.
    let dir = stage
        .and_then(Path::parent)
        .unwrap_or(Path::new(""))
        .to_owned();
    Some(Image {
        dir,
        dev: image.identity.dev,
        ino: image.identity.ino.try_into().ok()?,
        #[cfg(target_os = "macos")]
        signed,
        mode: image.mode,
        digest,
        objects: objects.clone(),
    })
}

fn published(image: Image) -> Option<Product> {
    let ours = |md: fs::Metadata| md.is_file() && (md.dev(), md.ino()) == (image.dev, image.ino);
    let path = fs::read_dir(&image.dir)
        .ok()?
        .flatten()
        .find(|entry| entry.ino() == image.ino && entry.metadata().is_ok_and(ours))?
        .path();
    let verify = |digest: String| {
        let checked = verified_file(&path, &digest, None, Some(image.mode))?;
        Some((digest, checked))
    };
    #[cfg(target_os = "macos")]
    let (digest, checked) = image.signed.and_then(verify).or_else(|| verify(image.digest))?;
    #[cfg(not(target_os = "macos"))]
    let (digest, checked) = verify(image.digest)?;
    if checked.identity.dev != image.dev || checked.identity.ino != u128::from(image.ino) {
        return None;
    }
    Some(Product {
        path,
        mode: image.mode,
        digest,
        objects: image.objects,
        archive_symbols: ShardSymbols::new(),
    })
}

/// Keeps the lock of [`State::share_lock`] from the programs this process
/// starts: a server that `blood run` leaves behind has no use for it.
pub(super) fn withhold(lock: RawFd) {
    // SAFETY: only changes a flag of a descriptor.
    unsafe { libc::fcntl(lock, libc::F_SETFD, libc::FD_CLOEXEC) };
}

// ---------------------------------------------------------------- blood run

/// The first line starts Forge. The second says what Forge is to start.
fn launcher(runner: &Path, program: &str) -> String {
    format!("#!{} --forge-blood-run\n{program}\n", runner.display())
}

fn program_of(launcher: &[u8]) -> Option<&str> {
    let line = launcher.split(|&byte| byte == b'\n').nth(1)?;
    str::from_utf8(line)
        .ok()
        .filter(|digest| valid_blob_id(digest))
}

/// Puts a launcher in the place of the linked `image`, and the image where
/// the launcher finds it. `state` is this build's own directory if nothing
/// is to outlive the build.
pub(super) fn install_program(
    state: &Path,
    runner: &Path,
    image: &Path,
    objects: &Members,
) -> io::Result<()> {
    use std::io::Write as _;
    // Distinct objects can link to identical bytes after stripping. A
    // launcher must keep the receipt of its own link in that case too.
    let image_digest = hash::hex_of(&fs::read(image)?);
    let receipt = serde_json::to_vec(&(image_digest, objects))?;
    let digest = hash::hex_of(&receipt);
    let programs = state.join("programs");
    let dir = programs.join(&digest);
    create_private_dir_all(&programs)?;
    keep_latest(&programs);
    write(&dir.with_extension("json"), &receipt)?;
    // An earlier link can have made the same program.
    remove(&dir)?;
    create_private_dir_all(&dir)?;
    // Blood only names the image once it is out of staging.
    let program = dir.join("unnamed");
    if fs::rename(image, &program).is_err() {
        // The staging directory can be on another file system.
        fs::copy(image, &program)?;
        fs::remove_file(image)?;
    }
    let mut file = File::options()
        .create_new(true)
        .write(true)
        .mode(0o700)
        .open(image)?;
    // /bin/sh would strip DYLD_* on macOS and drop names such as app.config
    // on Linux. The kernel invokes Forge directly.
    file.write_all(launcher(runner, &digest).as_bytes())
}

fn keep_latest(programs: &Path) {
    let mut found: Vec<_> = fs::read_dir(programs)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().extension().is_none())
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect();
    found.sort_unstable();
    let excess = (found.len() + 1).saturating_sub(PROGRAMS);
    for (_, dir) in found.drain(..excess) {
        let _ = remove(&dir);
        for part in ["json", "seen"] {
            let _ = fs::remove_file(dir.with_extension(part));
        }
    }
}

/// The program `launcher` stands for, and its application objects. Its file
/// has the launcher's name, which Blood chose: programs show it in their help
/// and errors, from `argv[0]` or the path of their executable.
pub(super) fn program(state: &Path, launcher: &Path) -> Option<(PathBuf, File, Members)> {
    let text = fs::read(launcher).ok()?;
    let digest = program_of(&text)?;
    let dir = state.join("programs").join(digest);
    let path = dir.join(launcher.file_name()?);
    if !path.exists() {
        let only = fs::read_dir(&dir).ok()?.next()?.ok()?;
        fs::rename(only.path(), &path).ok()?;
    }
    let receipt = fs::read(dir.with_extension("json")).ok()?;
    if !hash::matches(&receipt, digest) {
        return None;
    }
    let (image, objects): (String, Members) = serde_json::from_slice(&receipt).ok()?;
    let file = verified_file(&path, &image, Some(&dir.with_extension("seen")), None)?;
    (!objects.is_empty()).then_some((path, file.file, objects))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn script_limit_is_conservative_on_unknown_kernels() {
        for release in ["", "5", "5.0.20", "4.20.8", "current"] {
            assert_eq!(script_limit(release), 126);
        }
        for release in ["5.1.0", "6.12.0-custom"] {
            assert_eq!(script_limit(release), 254);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn use_long_launchers_only_if_the_kernel_can_start_them() {
        let temp = crate::private_tmp::PrivateDir::new("line").unwrap();
        let dir = temp.path().join("d".repeat(115));
        fs::create_dir(&dir).unwrap();
        let runner = dir.join(super::super::cc::RUNNER);
        std::os::unix::fs::symlink("/bin/true", &runner).unwrap();
        let script = dir.join("start");
        fs::write(&script, launcher(&runner, "test")).unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
        let starts = Command::new(script).status().is_ok_and(|s| s.success());
        assert_eq!(shebang_safe(&dir), starts);
        assert!(!shebang_safe(&dir.join("two words")));
        assert!(!shebang_safe(&dir.join("é".repeat(80))));
    }

    #[test]
    fn publication_cannot_certify_a_rewrite_on_the_staged_inode() {
        let scratch = crate::private_tmp::PrivateDir::new("publication").unwrap();
        let root = scratch.path();
        let state = State {
            dir: root.join("state"),
            lock: claim(&root.join("state")).unwrap(),
            compiler: String::new(),
            command: Some("command".into()),
            fresh: false,
        };
        let stage = root.join(".b2-link-test");
        fs::create_dir(&stage).unwrap();
        let staged = stage.join("image");
        let output = root.join("app");
        let objects = vec![("function".into(), hash::hex_of(b"obj"), "Forge".into())];
        for change in ["none", "rewrite", "mode", "replace"] {
            fs::write(&staged, "original").unwrap();
            fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)).unwrap();
            linked(root, &staged, &objects).unwrap();
            let held = File::open(&staged).unwrap();
            fs::rename(&staged, &output).unwrap();
            write(&state.receipts().join("native"), b"proof").unwrap();
            match change {
                "rewrite" => {
                    fs::write(&output, "modified").unwrap();
                    assert_eq!(
                        held.metadata().unwrap().ino(),
                        output.metadata().unwrap().ino()
                    );
                }
                "mode" => fs::set_permissions(&output, fs::Permissions::from_mode(0o700)).unwrap(),
                "replace" => {
                    fs::copy(&output, &staged).unwrap();
                    fs::rename(&staged, &output).unwrap();
                }
                _ => {}
            }
            state.settle(root).unwrap();
            assert!(!state.receipts().exists());
            assert_eq!(state.build().join("finished").exists(), change == "none");
            assert_eq!(state.retained().is_some(), change == "none");
        }
    }

    #[test]
    fn identical_images_keep_the_objects_of_each_link() {
        let scratch = crate::private_tmp::PrivateDir::new("blood-program").unwrap();
        let state = scratch.path();
        let install = |name: &str| {
            let image = state.join(name);
            let objects = vec![(
                "blood$pkg.main$id".into(),
                hash::hex_of(name.as_bytes()),
                "Forge".into(),
            )];
            fs::write(&image, "same executable").unwrap();
            fs::set_permissions(&image, fs::Permissions::from_mode(0o700)).unwrap();
            install_program(state, &state.join("runner"), &image, &objects).unwrap();
            (image, objects)
        };
        let (first, a) = install("first");
        let (second, b) = install("second");
        assert_eq!(program(state, &first).unwrap().2, a);
        assert_eq!(program(state, &second).unwrap().2, b);
        let receipt = |launcher: &Path| {
            let text = fs::read(launcher).unwrap();
            state
                .join("programs")
                .join(program_of(&text).unwrap())
                .with_extension("json")
        };
        fs::copy(receipt(&second), receipt(&first)).unwrap();
        assert!(program(state, &first).is_none());
    }
}
