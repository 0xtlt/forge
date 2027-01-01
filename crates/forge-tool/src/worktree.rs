//! `forge worktree seed [FROM]`: start a git worktree with the dependencies
//! another checkout has already built.
//!
//! What is copied is decided unit by unit, and only units whose reuse Cargo
//! can judge correctly from another directory:
//!
//! * Packages from a registry or a git repository: every source rustc listed
//!   in the unit's dep-info is in Cargo's home (or was generated in the
//!   target directory). Cargo identifies those by version. It compares the
//!   sources of the workspace's own packages and of path dependencies with
//!   the build by modification time, and a worktree checked out before the
//!   other one was built would pass for fresh with different sources. Those
//!   units stay behind, with their fingerprints, and Cargo builds them.
//! * Units that contain no path of the other checkout. Artifacts that
//!   embed one, such as a binary using `env!("OUT_DIR")` or a CMake cache,
//!   stay behind. A build script's own `OUT_DIR` in
//!   what it told Cargo is rewritten, as Cargo itself does.
//!
//! Final binaries, documentation and live incremental directories stay
//! behind. Small per-profile references let a divergent first build start
//! from an immutable portable session after checking its own unit key.
//! Seeding prefers copy-on-write clones, then read-only hardlinks for
//! immutable library outputs, then copies. All keep their modification
//! times, which Cargo compares with each other.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::front;
use crate::store::{self, LinkMode, Method};

/// Environment variable controlling transparent auto-seeding on secondary Git
/// worktrees. Enabled by default when unset or empty; disabled when set to
/// `"0"`, `"false"`, `"off"`, or `"no"` (ASCII case-insensitive, ignoring
/// surrounding whitespace).
pub(crate) const AUTO_SEED_ENV: &str = "FORGE_AUTO_SEED";

/// Whether transparent worktree auto-seeding is enabled for the given
/// `FORGE_AUTO_SEED` value.
pub(crate) fn auto_seed_enabled(val: Option<&OsStr>) -> bool {
    let Some(val) = val.and_then(OsStr::to_str) else {
        return true;
    };
    !matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

fn is_auto_seed_subcommand(subcommand: Option<&str>) -> bool {
    matches!(
        subcommand,
        Some("build" | "b" | "test" | "t" | "check" | "c" | "run" | "r")
    )
}

fn auto_seed_verbose(quiet: bool) -> bool {
    !quiet && std::env::var_os("FORGE_VERBOSE").is_some_and(|v| !v.is_empty() && v != "0")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SecondaryWorktree {
    worktree_root: PathBuf,
    main_worktree: PathBuf,
}

/// Returns `true` if a Git `config` file sets `bare = true` in `[core]`.
fn is_bare_git_config(config_path: &Path) -> bool {
    let Ok(text) = fs::read_to_string(config_path) else {
        return false;
    };
    let mut in_core = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            if let Some(section) = rest.split(']').next() {
                in_core = section.trim().eq_ignore_ascii_case("core");
            }
            continue;
        }
        if in_core
            && let Some((key, val)) = line.split_once('=')
            && key.trim().eq_ignore_ascii_case("bare")
        {
            let v = val.split(['#', ';']).next().unwrap_or("").trim();
            return v.eq_ignore_ascii_case("true") || v == "1" || v.eq_ignore_ascii_case("yes");
        }
    }
    false
}

/// Detects whether `start` is inside a secondary Git worktree (`.git` is a
/// regular file containing `gitdir: .../worktrees/...` belonging to a non-bare
/// main worktree). Performs pure filesystem inspection with zero subprocesses
/// on main checkouts, non-git directories, submodules, bare repositories, and
/// standard secondary worktrees.
fn detect_secondary_worktree(start: &Path) -> Option<SecondaryWorktree> {
    let start_canon = start.canonicalize().unwrap_or_else(|_| start.to_path_buf());
    let mut worktree_root = None;
    for ancestor in start_canon.ancestors() {
        let dot_git = ancestor.join(".git");
        match fs::symlink_metadata(&dot_git) {
            Ok(md) if md.is_dir() => return None,
            Ok(md) if md.is_file() => {
                worktree_root = Some(ancestor.to_path_buf());
                break;
            }
            Ok(_) => return None,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        }
    }
    let worktree_root = worktree_root?;
    let text = fs::read_to_string(worktree_root.join(".git")).ok()?;
    let first_line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let raw_gitdir = first_line.strip_prefix("gitdir:")?.trim();
    if raw_gitdir.is_empty() {
        return None;
    }
    let gitdir_path = if Path::new(raw_gitdir).is_absolute() {
        PathBuf::from(raw_gitdir)
    } else {
        worktree_root.join(raw_gitdir)
    };
    let gitdir = gitdir_path.canonicalize().ok()?;
    if !gitdir.is_dir() {
        return None;
    }
    // Only Git worktree admin directories (`<common-git-dir>/worktrees/<name>`),
    // never submodule directories (`.../.git/modules/<name>`).
    if gitdir.parent().and_then(Path::file_name) != Some(OsStr::new("worktrees")) {
        return None;
    }
    let common_git_dir = match fs::read_to_string(gitdir.join("commondir")) {
        Ok(rel) => {
            let trimmed = rel.trim();
            if trimmed.is_empty() {
                return None;
            }
            let p = Path::new(trimmed);
            let joined = if p.is_absolute() { p.to_path_buf() } else { gitdir.join(p) };
            joined.canonicalize().ok()?
        }
        Err(_) => gitdir.parent()?.parent()?.canonicalize().ok()?,
    };
    if !common_git_dir.is_dir() || is_bare_git_config(&common_git_dir.join("config")) {
        return None;
    }
    let worktree_root = worktree_root.canonicalize().ok()?;
    let main_worktree = if common_git_dir.file_name() == Some(OsStr::new(".git")) {
        common_git_dir.parent()?.canonicalize().ok()?
    } else {
        let list = git(&worktree_root, &["worktree", "list", "--porcelain"]).ok()?;
        let main = main_worktree(&list)?;
        Path::new(main).canonicalize().ok()?
    };
    if main_worktree == worktree_root || !main_worktree.is_dir() {
        return None;
    }
    Some(SecondaryWorktree { worktree_root, main_worktree })
}

fn targets_overlap(dest_canon: &Path, source_canon: &Path) -> bool {
    dest_canon == source_canon
        || dest_canon.starts_with(source_canon)
        || source_canon.starts_with(dest_canon)
}

fn dir_is_absent_or_empty(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Ok(md) if md.is_dir() => fs::read_dir(path).is_ok_and(|mut rd| rd.next().is_none()),
        _ => false,
    }
}

fn is_seedable_profile_dir(dir: &Path) -> bool {
    real_dir(&dir.join("build"))
        || real_dir(&dir.join(".fingerprint"))
        || real_dir(&dir.join(".forge-snapshots"))
}

// A second Cargo process could populate the destination before the first
// finishes scanning a large target directory and publishing its profiles.
const AUTO_SEED_LOCK_TIMEOUT: Duration = Duration::from_secs(60);

fn acquire_auto_seed_lock(lock_dir: &Path, dest_canon: &Path, timeout: Duration) -> Result<store::FileLock> {
    store::create_private_dir_all(lock_dir)
        .map_err(|e| format!("cannot create {}: {e}", lock_dir.display()))?;
    let key = crate::hash::hex_of(dest_canon.as_os_str().as_encoded_bytes());
    let lock_path = lock_dir.join(format!("worktree-seed-{}.lock", &key[..32]));
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("cannot open {}: {e}", lock_path.display()))?;
    match store::try_lock_bounded(file, timeout) {
        Ok(Some(guard)) => Ok(guard),
        Ok(None) => Err(format!(
            "timed out after {timeout:?} waiting for another auto-seed of {}",
            dest_canon.display()
        )),
        Err(e) => Err(format!("cannot lock {}: {e}", lock_path.display())),
    }
}

/// Transparently seeds absent or empty profile directories in a secondary Git
/// worktree from the main worktree's `target/` before Cargo starts.
///
/// Waits only for another auto-seed of the same target, up to the timeout.
/// Errors are reported only under `FORGE_VERBOSE` and never stop the build.
pub(crate) fn maybe_auto_seed(
    parsed: &front::CargoArgs,
    project_dir: &Path,
    store_root: &Path,
    resolve_target: impl FnOnce() -> Option<(PathBuf, PathBuf, Vec<PathBuf>)>,
) {
    if !auto_seed_enabled(std::env::var_os(AUTO_SEED_ENV).as_deref()) {
        return;
    }
    if !is_auto_seed_subcommand(parsed.subcommand.as_deref()) {
        return;
    }
    if parsed
        .cargo
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| a == "--help" || a == "-h")
    {
        return;
    }
    let Some(wt) = detect_secondary_worktree(project_dir) else {
        return;
    };
    let Some((workspace_raw, dest_target_raw, dest_profiles)) = resolve_target() else {
        return;
    };
    match auto_seed_profiles(
        &wt,
        &workspace_raw,
        &dest_target_raw,
        &dest_profiles,
        &store::forge_home().join("locks"),
        (!parsed.no_store).then_some(store_root),
    ) {
        Ok(Some(summary)) => {
            if auto_seed_verbose(parsed.quiet) {
                eprintln!("forge: auto-{summary}");
            }
        }
        Ok(None) => {}
        Err(e) => {
            if auto_seed_verbose(parsed.quiet) {
                eprintln!("forge: auto-seed skipped: {e}");
            }
        }
    }
}

fn auto_seed_profiles(
    wt: &SecondaryWorktree,
    workspace_raw: &Path,
    dest_target_raw: &Path,
    dest_profiles: &[PathBuf],
    lock_dir: &Path,
    store_root: Option<&Path>,
) -> Result<Option<String>> {
    let workspace = workspace_raw
        .canonicalize()
        .map_err(|e| format!("{}: {e}", workspace_raw.display()))?;
    if !workspace.starts_with(&wt.worktree_root) {
        return Ok(None);
    }
    match fs::symlink_metadata(dest_target_raw) {
        Ok(md) if md.is_symlink() || !md.is_dir() => return Ok(None),
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            return Err(format!("{}: {e}", dest_target_raw.display()));
        }
        _ => {}
    }
    let missing: Vec<&PathBuf> = dest_profiles
        .iter()
        .filter(|p| dir_is_absent_or_empty(p))
        .collect();
    if missing.is_empty() {
        return Ok(None);
    }
    let relative = workspace.strip_prefix(&wt.worktree_root).unwrap_or(Path::new(""));
    let source_target = wt.main_worktree.join(relative).join("target");
    let Ok(source_real) = source_target.canonicalize() else {
        return Ok(None);
    };
    if !fs::metadata(&source_real).is_ok_and(|md| md.is_dir()) {
        return Ok(None);
    }
    let dest_abs = std::path::absolute(dest_target_raw).unwrap_or_else(|_| dest_target_raw.to_path_buf());
    let dest_canon = store::canonicalize_existing_prefix(&dest_abs);
    if targets_overlap(&dest_canon, &source_real) {
        return Ok(None);
    }

    // With --target, Cargo compiles build scripts in the host profile but
    // records their runs in the target profile. Keep the host in the
    // selection even when its destination is already populated.
    let mut source_profiles = Vec::new();
    let mut candidates = Vec::new();
    for dest_prof in dest_profiles {
        let Ok(rel_prof) = dest_prof.strip_prefix(dest_target_raw) else {
            continue;
        };
        if rel_prof.as_os_str().is_empty()
            || rel_prof.components().any(|c| !matches!(c, Component::Normal(_)))
        {
            continue;
        }
        let source_prof = source_real.join(rel_prof);
        if !is_seedable_profile_dir(&source_prof) || source_profiles.contains(&source_prof) {
            continue;
        }
        if missing.contains(&dest_prof) {
            candidates.push((source_prof.clone(), dest_canon.join(rel_prof)));
        }
        source_profiles.push(source_prof);
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let _seed_lock = acquire_auto_seed_lock(lock_dir, &dest_canon, AUTO_SEED_LOCK_TIMEOUT)?;
    match fs::symlink_metadata(&dest_canon) {
        Ok(md) if md.is_symlink() || !md.is_dir() => return Ok(None),
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            return Err(format!("{}: {e}", dest_canon.display()));
        }
        _ => {}
    }
    candidates.retain(|(_, dest_prof)| dir_is_absent_or_empty(dest_prof));
    if candidates.is_empty() {
        return Ok(None);
    }

    let _source_locks = lock(&source_real, false)?;
    let _dest_locks = lock(&dest_canon, true)?;

    let foreign = foreign_paths(&wt.worktree_root, &wt.main_worktree, relative, &source_target, &source_real, None);
    let cargo_home = cargo_homes();
    let all_units: Vec<_> = source_profiles.iter().flat_map(|profile| units(profile)).collect();
    let mut keep_by_profile: HashMap<&Path, Vec<&Unit>> = HashMap::new();
    for unit in select_seedable_units(&all_units, &source_real, &cargo_home, &foreign) {
        keep_by_profile.entry(&unit.profile).or_default().push(unit);
    }

    let store = store_root.map(store::Store::new);
    let mut copy_state = CopyState::new(store::link_mode());
    let mut total_units = 0usize;
    let mut kept_units = 0usize;
    let mut total_snapshots = 0usize;
    let mut seeded_any = false;
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());

    for (idx, (source_prof, dest_prof)) in candidates.iter().enumerate() {
        let keep = keep_by_profile.remove(source_prof.as_path()).unwrap_or_default();
        let may_have_snapshots = store.is_some() && real_dir(&source_prof.join(".forge-snapshots"));
        if keep.is_empty() && !may_have_snapshots {
            continue;
        }
        let Some(dest_parent) = dest_prof.parent() else {
            continue;
        };
        let created_dirs = missing_ancestors(dest_parent, &dest_canon);
        fs::create_dir_all(dest_parent)
            .map_err(|e| format!("cannot create {}: {e}", dest_parent.display()))?;
        let staging_prof = dest_parent.join(format!(".forge-seed-{}-{nanos}-{idx}", std::process::id()));
        fs::create_dir(&staging_prof)
            .map_err(|e| format!("cannot create {}: {e}", staging_prof.display()))?;

        let stage_res = (|| -> io::Result<(usize, bool)> {
            for unit in &keep {
                for piece in &unit.pieces {
                    let Ok(rel) = piece.strip_prefix(source_prof) else {
                        continue;
                    };
                    copy_piece(piece, &staging_prof.join(rel), source_prof, unit.kind, &mut copy_state)?;
                }
                unit.rewrite_profile(&source_real, source_prof, &staging_prof, &foreign, &dest_canon)?;
            }
            let snaps = store.as_ref().map_or(0, |store| {
                crate::wrapper::snapshot::seed(store, source_prof, &staging_prof)
            });
            if keep.is_empty() && snaps == 0 {
                return Ok((0, false));
            }
            fs::write(staging_prof.join(front::SEEDED_MARKER), b"")?;
            publish_profile(&staging_prof, dest_prof)?;
            ensure_cachedir_tag(&dest_canon)?;
            Ok((snaps, true))
        })();

        match stage_res {
            Ok((snaps, true)) => {
                total_units += all_units.iter().filter(|unit| unit.profile == *source_prof).count();
                kept_units += keep.len();
                total_snapshots += snaps;
                seeded_any = true;
            }
            Ok((_, false)) => {
                let _ = fs::remove_dir_all(&staging_prof);
                cleanup_empty_dirs(&created_dirs);
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&staging_prof);
                cleanup_empty_dirs(&created_dirs);
                return Err(format!("cannot seed {}: {e}", dest_prof.display()));
            }
        }
    }

    if !seeded_any {
        return Ok(None);
    }
    Ok(Some(format_seed_summary(
        kept_units,
        total_units,
        &wt.main_worktree,
        &copy_state.total,
        total_snapshots,
    )))
}

/// Returns the non-existent directories from `dir` up to (and including) `stop`
/// in deepest-first order so empty newly-created directories can be removed on
/// rollback without touching pre-existing directories.
fn missing_ancestors(dir: &Path, stop: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut cur = dir;
    loop {
        if !cur.exists() {
            out.push(cur.to_path_buf());
        } else {
            break;
        }
        if cur == stop {
            break;
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    out
}

fn cleanup_empty_dirs(dirs: &[PathBuf]) {
    for dir in dirs {
        let _ = fs::remove_dir(dir);
    }
}

fn ensure_cachedir_tag(target_dir: &Path) -> io::Result<()> {
    use std::io::Write;
    let path = target_dir.join("CACHEDIR.TAG");
    match File::options().write(true).create_new(true).open(&path) {
        Ok(mut f) => f.write_all(CACHEDIR_TAG.as_bytes()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e),
    }
}

/// Atomically publishes a staged profile directory into `dest_prof`.
/// Succeeds if `dest_prof` does not exist or is an empty directory; fails
/// atomically if another process already populated `dest_prof`.
fn publish_profile(staging_prof: &Path, dest_prof: &Path) -> io::Result<()> {
    fs::rename(staging_prof, dest_prof)
}

/// Cargo's mark of a target directory, which the wrapper looks for. Cargo
/// only adds it to a directory that it creates.
pub(crate) const CACHEDIR_TAG: &str = "Signature: 8a477f597d28d172789f06886806bc55\n# This file is a cache directory tag created by cargo.\n# For information about cache directory tags see https://bford.info/cachedir/\n";

const USAGE: &str = "usage: forge worktree seed [FROM] [--force]\n\n\
    Clones the dependencies built in another checkout of this repository\n\
    (default: the main worktree) into this worktree's target directory.\n\
    Also seeds references to portable incremental snapshots in the store.\n\n\
    \x20 --force   replace an existing target directory";

pub fn cmd(args: &[String]) -> i32 {
    let (mut force, mut from) = (false, None);
    match args.split_first() {
        Some((cmd, rest)) if cmd == "seed" => {
            for a in rest {
                match a.as_str() {
                    "--force" | "-f" => force = true,
                    "-h" | "--help" => {
                        println!("{USAGE}");
                        return 0;
                    }
                    _ if a.starts_with('-') || from.is_some() => {
                        eprintln!("{USAGE}");
                        return 2;
                    }
                    _ => from = Some(Path::new(a)),
                }
            }
        }
        Some((help, [])) if help == "-h" || help == "--help" => {
            println!("{USAGE}");
            return 0;
        }
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    }
    match seed(from, force) {
        Ok(line) => {
            println!("forge: {line}");
            0
        }
        Err(e) => {
            eprintln!("forge: worktree seed: {e}");
            1
        }
    }
}

type Result<T> = std::result::Result<T, String>;

fn git(dir: &Path, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("git");
    // Inside a hook these name the repository that runs it.
    for var in ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_OBJECT_DIRECTORY"] {
        cmd.env_remove(var);
    }
    let out = cmd.arg("-C").arg(dir).args(args).stdin(Stdio::null()).output().map_err(|e| format!("cannot run git: {e}"))?;
    if !out.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    String::from_utf8(out.stdout).map(|s| s.trim_end().to_string()).map_err(|_| "git printed a path that is not Unicode".into())
}

fn toplevel(dir: &Path) -> Result<PathBuf> {
    let top = PathBuf::from(git(dir, &["rev-parse", "--show-toplevel"])?);
    top.canonicalize().map_err(|e| format!("{}: {e}", top.display()))
}

/// The main worktree comes first in git's list.
fn main_worktree(porcelain: &str) -> Option<&str> {
    let first = porcelain.split("\n\n").next()?;
    if first.lines().any(|l| l == "bare") {
        return None;
    }
    first.lines().find_map(|l| l.strip_prefix("worktree "))
}

fn same_repository(a: &Path, b: &Path) -> bool {
    let common = |dir| git(dir, &["rev-parse", "--git-common-dir"]).ok().and_then(|p| dir.join(p).canonicalize().ok());
    let roots = |dir| git(dir, &["rev-list", "--max-parents=0", "HEAD"]).ok();
    common(a).is_some_and(|dir| Some(dir) == common(b))
        || matches!((roots(a), roots(b)), (Some(a), Some(b)) if a.lines().any(|root| b.lines().any(|r| r == root)))
}

fn seed(from: Option<&Path>, force: bool) -> Result<String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let here = toplevel(&cwd)?;
    let source = match from {
        Some(dir) => toplevel(dir)?,
        None => {
            let list = git(&here, &["worktree", "list", "--porcelain"])?;
            let main = main_worktree(&list).ok_or("the main worktree is bare: name a checkout to seed from")?;
            toplevel(Path::new(main))?
        }
    };
    if source == here {
        return Err(match from {
            Some(_) => "FROM is this worktree".into(),
            None => "this is the main worktree: name the checkout to seed from".into(),
        });
    }
    if !same_repository(&here, &source) {
        return Err(format!("{} is not a checkout of this repository", source.display()));
    }
    for var in ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"] {
        if std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
            return Err(format!("{var} is set: builds here do not use the worktree's own target directory"));
        }
    }
    if front::cargo_config_sets_target_or_build_dir(&cwd) {
        return Err("a cargo config sets the target directory: builds here may not use the worktree's own".into());
    }
    let workspace = workspace_root(&cwd, &here);
    let relative = workspace.strip_prefix(&here).unwrap_or(Path::new(""));
    let source_target = source.join(relative).join("target");
    let dest = workspace.join("target");

    // A linked target directory belongs to others too.
    match fs::symlink_metadata(&dest) {
        Ok(md) if md.is_symlink() => {
            return Err(format!("{} is a symbolic link: left as it is (remove the link to seed a target directory of its own)", dest.display()));
        }
        Ok(md) if !md.is_dir() => return Err(format!("{} is not a directory", dest.display())),
        Ok(_) if !force && fs::read_dir(&dest).map_err(|e| format!("{}: {e}", dest.display()))?.next().is_some() => {
            return Err(format!("{} is not empty: pass --force to replace it", dest.display()));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", dest.display())),
    }
    let real = source_target.canonicalize().map_err(|_| format!("nothing to seed from: {} does not exist", source_target.display()))?;
    if dest.canonicalize().is_ok_and(|dest| dest == real || dest.starts_with(&real) || real.starts_with(&dest)) {
        return Err(format!("{} is already the target directory of {}", dest.display(), source.display()));
    }

    let _source_locks = lock(&real, false)?;
    let _dest_locks = lock(&dest, true)?;
    let foreign = foreign_paths(&here, &source, relative, &source_target, &real, from);

    let source_profiles = profiles(&real);
    let units: Vec<Unit> = source_profiles
        .iter()
        .flat_map(|profile| units(profile))
        .collect();
    let cargo_home = cargo_homes();
    let keep = select_seedable_units(&units, &real, &cargo_home, &foreign);

    // Another machine or container can have this process id in the same
    // directory. Only a directory made here is removed below.
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let staging = workspace.join(format!(".forge-seed-{}-{nanos}", std::process::id()));
    fs::create_dir(&staging).map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
    let store = store::Store::new(&store::Store::default_root());
    let mut snapshots = 0;
    let mut copy_state = CopyState::new(store::link_mode());
    let result = (|| -> io::Result<()> {
        for unit in &keep {
            let rel_prof = unit.profile.strip_prefix(&real).map_err(io::Error::other)?;
            let staging_prof = staging.join(rel_prof);
            for piece in &unit.pieces {
                let Ok(rel) = piece.strip_prefix(&real) else { continue };
                copy_piece(piece, &staging.join(rel), &unit.profile, unit.kind, &mut copy_state)?;
            }
            unit.rewrite_profile(&real, &unit.profile, &staging_prof, &foreign, &dest)?;
        }
        // A workspace with no third-party dependencies may still have
        // portable sessions. Keep Cargo's first build cold in both cases.
        for profile in &source_profiles {
            let dest_profile = staging.join(profile.strip_prefix(&real).map_err(io::Error::other)?);
            let count = crate::wrapper::snapshot::seed(&store, profile, &dest_profile);
            snapshots += count;
            if count > 0 || real_dir(&dest_profile) {
                fs::write(dest_profile.join(front::SEEDED_MARKER), b"")?;
            }
        }
        if keep.is_empty() && snapshots == 0 {
            return Err(io::Error::other(format!(
                "{} has no dependency or snapshot that can be reused",
                source_target.display()
            )));
        }
        fs::write(staging.join("CACHEDIR.TAG"), CACHEDIR_TAG)?;
        publish(&staging, &dest, force)
    })();
    if let Err(e) = result {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("cannot seed {}: {e}", dest.display()));
    }
    Ok(format_seed_summary(keep.len(), units.len(), &source, &copy_state.total, snapshots))
}

fn foreign_paths(
    here: &Path,
    source: &Path,
    relative: &Path,
    source_target: &Path,
    real: &Path,
    from: Option<&Path>,
) -> Vec<Vec<u8>> {
    // The ways the other checkout's paths can be spelled in its outputs.
    let mut paths = vec![source.to_path_buf(), source.join(relative), source_target.to_path_buf(), real.to_path_buf()];
    if let Some(dir) = from {
        paths.extend(std::path::absolute(dir));
    }
    if let Ok(list) = git(here, &["worktree", "list", "--porcelain"]) {
        // As git, and so a shell, spells it.
        paths.extend(
            list.lines()
                .filter_map(|l| l.strip_prefix("worktree "))
                .map(PathBuf::from)
                .filter(|p| p.canonicalize().is_ok_and(|p| p == source)),
        );
    }
    let mut foreign: Vec<Vec<u8>> = paths.iter().map(|p| p.as_os_str().as_encoded_bytes().to_vec()).collect();
    foreign.sort();
    foreign.dedup();
    foreign
}

fn select_seedable_units<'a>(
    all_units: &'a [Unit],
    source_target: &Path,
    cargo_home: &[PathBuf],
    foreign: &[Vec<u8>],
) -> Vec<&'a Unit> {
    let states: Vec<State> = all_units.iter().map(|u| u.state(source_target, cargo_home)).collect();
    // A build script's run says nothing about where its package is from:
    // the script's own compilation does.
    let (mut pinned, mut local): (HashMap<&str, bool>, HashMap<&str, bool>) = Default::default();
    for (u, s) in all_units.iter().zip(&states) {
        match s {
            State::Pinned if u.kind == UnitKind::BuildScript => drop(pinned.insert(&u.package, true)),
            State::Local => drop(local.insert(&u.package, true)),
            _ => {}
        }
    }
    all_units
        .iter()
        .zip(&states)
        .filter(|(u, s)| !local.contains_key(u.package.as_str()) && (**s == State::Pinned || (**s == State::Run && pinned.contains_key(u.package.as_str()))))
        .map(|(u, _)| u)
        .filter(|u| u.relocatable(foreign))
        .collect()
}

fn format_seed_summary(
    kept: usize,
    total_units: usize,
    source: &Path,
    copied: &Copied,
    snapshots: usize,
) -> String {
    let transfer = if copied.copied == 0 && copied.hardlinked == 0 {
        format!("{} cloned, no extra disk", store::human(copied.bytes))
    } else if copied.hardlinked == 0 {
        format!("{} copied", store::human(copied.bytes))
    } else if copied.copied == 0 {
        format!("{} hardlinked, no extra disk", store::human(copied.bytes))
    } else {
        format!(
            "{} ({} hardlinked, {} copied)",
            store::human(copied.bytes),
            store::human(copied.hardlinked),
            store::human(copied.copied),
        )
    };
    format!(
        "seeded {kept} of {total_units} units from {} ({transfer}, {snapshots} snapshot references); cargo builds the others (this repository's crates, and what names the other checkout)",
        source.display(),
    )
}

/// Puts the finished directory in place. Only `--force` replaces files, and
/// then the old ones are removed once the new ones are there.
fn publish(staging: &Path, dest: &Path, force: bool) -> io::Result<()> {
    if !force {
        // Neither step succeeds if a build started here in the meantime.
        return match fs::remove_dir(dest) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => fs::rename(staging, dest),
        };
    }
    let old = staging.with_extension("old");
    match fs::rename(dest, &old) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return fs::rename(staging, dest),
        Err(e) => return Err(e),
    }
    if let Err(e) = fs::rename(staging, dest) {
        let _ = fs::rename(&old, dest);
        return Err(e);
    }
    let _ = fs::remove_dir_all(old);
    Ok(())
}

/// The workspace `cwd` is in, or the top of the worktree.
fn workspace_root(cwd: &Path, top: &Path) -> PathBuf {
    let located = |cargo: PathBuf| {
        Command::new(cargo)
            .args(["locate-project", "--workspace", "--message-format", "plain"])
            .current_dir(cwd)
            .stderr(Stdio::null())
            .output()
            .ok()
    };
    front::real_cargo(front::proxy("cargo"))
        .ok()
        .and_then(located)
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|manifest| Path::new(manifest.trim_end()).parent()?.canonicalize().ok())
        .filter(|root| root.starts_with(top))
        .unwrap_or_else(|| top.to_owned())
}

fn cargo_homes() -> Vec<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|h| h.join(".cargo")))
        .unwrap_or_default();
    let mut homes = vec![home.clone()];
    homes.extend(home.canonicalize());
    homes.iter().flat_map(|h| [h.join("registry/src"), h.join("git/checkouts")]).collect()
}

/// Cargo's locks of every profile: no build runs while its files are copied
/// or replaced. A build that has only begun has its lock and nothing else that
/// tells a profile, so every directory one could be in is asked.
fn lock(target: &Path, exclusive: bool) -> Result<Vec<File>> {
    let mut held = Vec::new();
    let below = |dirs: &[PathBuf]| dirs.iter().flat_map(|dir| children(dir)).filter(|d| real_dir(d)).collect::<Vec<_>>();
    let top = vec![target.to_owned()];
    let profiles = below(&top);
    let of_triples = below(&profiles);
    for dir in [top, profiles, of_triples].concat() {
        for name in [".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock"] {
            let Ok(file) = File::options().read(true).write(exclusive).open(dir.join(name)) else { continue };
            let locked = if exclusive { file.try_lock() } else { file.try_lock_shared() };
            match locked {
                Ok(()) => held.push(file),
                Err(fs::TryLockError::WouldBlock) => return Err(format!("a build is running in {}: try again when it is done", target.display())),
                // Cargo does without locks on such a filesystem too.
                Err(fs::TryLockError::Error(_)) => {}
            }
        }
    }
    Ok(held)
}

fn children(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

fn real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|md| md.is_dir())
}

/// `target/<profile>` and `target/<triple>/<profile>`.
fn profiles(target: &Path) -> Vec<PathBuf> {
    let is_profile = |dir: &PathBuf| real_dir(&dir.join("build")) || real_dir(&dir.join(".fingerprint"));
    let mut found = Vec::new();
    for dir in children(target).into_iter().filter(|d| real_dir(d)) {
        if is_profile(&dir) {
            found.push(dir);
        } else {
            found.extend(children(&dir).into_iter().filter(|d| real_dir(d) && is_profile(d)));
        }
    }
    found
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnitKind {
    Run,
    BuildScript,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Compiled from sources that a registry or a git revision pins.
    Pinned,
    /// The run of a build script.
    Run,
    /// Compiled from anything else.
    Local,
    /// Not finished, or not understood.
    Unknown,
}

struct Unit {
    package: String,
    kind: UnitKind,
    /// The profile directory (`target/<profile>` or `target/<triple>/<profile>`)
    /// containing this unit's pieces.
    profile: PathBuf,
    /// The files and directories this unit owns.
    pieces: Vec<PathBuf>,
    /// What the build script printed, and where it was told to write.
    run: Option<[PathBuf; 2]>,
}

fn hash_suffix(name: &str) -> Option<(&str, &str)> {
    let (stem, hash) = name.rsplit_once('-')?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some((stem, hash))
}

fn unit(package: &str, profile: &Path, fingerprint: &Path, pieces: Vec<PathBuf>) -> Option<Unit> {
    let names: Vec<String> = children(fingerprint).iter().filter_map(|p| Some(p.file_name()?.to_str()?.to_string())).collect();
    let record = names.iter().find(|n| n.ends_with(".json"))?.strip_suffix(".json")?;
    // Cargo empties the record of a unit it is about to build.
    if fs::metadata(fingerprint.join(record)).map_or(0, |md| md.len()) == 0 {
        return None;
    }
    let kind = match record {
        _ if record.starts_with("run-build-script-") => UnitKind::Run,
        _ if record.starts_with("build-script-") => UnitKind::BuildScript,
        _ => UnitKind::Other,
    };
    Some(Unit { package: package.to_string(), kind, profile: profile.to_path_buf(), pieces, run: None })
}

/// The finished units of a profile, in either of Cargo's layouts:
/// `build/<package>/<hash>/{fingerprint,out,run}`, or
/// `.fingerprint/<package>-<hash>`, `build/<package>-<hash>` and
/// `deps/*-<hash>.*`.
fn units(profile: &Path) -> Vec<Unit> {
    let mut found = Vec::new();
    let build = Some(profile.join("build")).filter(|d| real_dir(d));
    for package in build.iter().flat_map(|d| children(d)).filter(|d| real_dir(d)) {
        let Some(name) = package.file_name().and_then(OsStr::to_str) else { continue };
        for dir in children(&package).into_iter().filter(|d| real_dir(&d.join("fingerprint"))) {
            if let Some(mut u) = unit(name, profile, &dir.join("fingerprint"), vec![dir.clone()]) {
                u.run = (u.kind == UnitKind::Run).then(|| [dir.join("run/stdout"), dir.join("run/root-output")]);
                found.push(u);
            }
        }
    }
    let mut deps: HashMap<String, Vec<PathBuf>> = HashMap::new();
    // A directory reached through a link could be anywhere: only what is
    // really below the target directory is a unit's.
    for dir in [profile.join("deps"), profile.join("deps/.forge-ids")].into_iter().filter(|d| real_dir(d)) {
        for file in children(&dir) {
            let name = file.file_name().and_then(OsStr::to_str).unwrap_or("");
            if let Some((_, hash)) = hash_suffix(name.split('.').next().unwrap_or("")) {
                deps.entry(hash.to_string()).or_default().push(file);
            }
        }
    }
    let fingerprints = Some(profile.join(".fingerprint")).filter(|d| real_dir(d));
    for fingerprint in fingerprints.iter().flat_map(|d| children(d)) {
        let Some((name, hash)) = fingerprint.file_name().and_then(OsStr::to_str).and_then(hash_suffix) else { continue };
        let mut pieces = vec![fingerprint.clone()];
        let build = profile.join("build").join(format!("{name}-{hash}"));
        if real_dir(&build) {
            pieces.push(build.clone());
        }
        pieces.extend(deps.remove(hash).unwrap_or_default());
        if let Some(mut u) = unit(name, profile, &fingerprint, pieces) {
            u.run = (u.kind == UnitKind::Run).then(|| [build.join("output"), build.join("root-output")]);
            found.push(u);
        }
    }
    found
}

/// Every file below `path`. `None` when there is something a copy cannot
/// reproduce, such as a link out of its directory.
fn files(path: &Path, out: &mut Vec<PathBuf>) -> Option<()> {
    let md = fs::symlink_metadata(path).ok()?;
    if md.is_dir() {
        for entry in fs::read_dir(path).ok()? {
            files(&entry.ok()?.path(), out)?;
        }
    } else if md.is_symlink() {
        sibling_link(path)?;
    } else if md.is_file() {
        out.push(path.to_owned());
    } else {
        return None;
    }
    Some(())
}

/// The target of a link to a file or directory beside it.
fn sibling_link(path: &Path) -> Option<PathBuf> {
    let target = fs::read_link(path).ok()?;
    let mut parts = target.components();
    (matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none()).then_some(target)
}

fn is_dep_info(path: &Path) -> bool {
    path.extension() == Some(OsStr::new("d"))
}

/// The directory `from` replaced by `to` in dep-info text: as it is in a
/// rule's output, space-escaped as it is in its inputs (see
/// `wrapper::Paths::depinfo_paths`).
fn replace_depinfo_dir(text: &str, from: &str, to: &str) -> String {
    let (from, to) = (format!("{from}/"), format!("{to}/"));
    let (escaped_from, escaped_to) = (from.replace(' ', "\\ "), to.replace(' ', "\\ "));
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.starts_with('#') {
            out.push_str(&line.replace(from.as_str(), to.as_str()));
            continue;
        }
        match line.split_once(": ") {
            Some((output, inputs)) if !inputs.contains(": ") => {
                out.push_str(&output.replace(from.as_str(), to.as_str()));
                out.push_str(": ");
                out.push_str(&inputs.replace(escaped_from.as_str(), escaped_to.as_str()));
            }
            // An empty rule for a source file: inputs only.
            None if line.trim_end_matches(['\r', '\n']).ends_with(':') => {
                out.push_str(&line.replace(escaped_from.as_str(), escaped_to.as_str()));
            }
            _ => out.push_str(line),
        }
    }
    out
}

impl Unit {
    fn files(&self) -> Option<Vec<PathBuf>> {
        let mut found = Vec::new();
        for piece in &self.pieces {
            files(piece, &mut found)?;
        }
        Some(found)
    }

    fn state(&self, target: &Path, cargo_home: &[PathBuf]) -> State {
        if self.kind == UnitKind::Run {
            return State::Run;
        }
        let Some(files) = self.files() else { return State::Unknown };
        let mut pinned = false;
        for file in files.iter().filter(|f| is_dep_info(f)) {
            let Ok(text) = fs::read_to_string(file) else { return State::Unknown };
            // rustc adds an empty rule for every source.
            for source in text.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.strip_suffix(':')) {
                let source = crate::normalized_path(Path::new(&source.replace("\\ ", " ")));
                if cargo_home.iter().any(|home| source.starts_with(home)) {
                    pinned = true;
                } else if !(source.starts_with(target) || source.canonicalize().is_ok_and(|s| s.starts_with(target))) {
                    return State::Local;
                }
            }
        }
        if pinned { State::Pinned } else { State::Unknown }
    }

    /// Does nothing in this unit name the other checkout? Cargo reads a
    /// compilation's dep-info once. A script's output names its own
    /// `OUT_DIR`, and a compiled script is only run where it is fresh.
    fn relocatable(&self, foreign: &[Vec<u8>]) -> bool {
        let mentions = |bytes: &[u8]| foreign.iter().any(|path| memchr::memmem::find(bytes, path).is_some());
        let Some(files) = self.files() else { return false };
        // Debug information can hold a path in two parts. The end of it, with
        // the unit's hash, stays in one.
        let mut tail = None;
        if let Some([stdout, root]) = &self.run {
            let (Ok(text), Ok(out_dir)) = (fs::read_to_string(stdout), fs::read_to_string(root)) else { return false };
            if out_dir.is_empty() || mentions(text.replace(&out_dir, "").as_bytes()) {
                return false;
            }
            tail = Path::new(&out_dir).parent().and_then(Path::file_name).and_then(OsStr::to_str).map(|hash| format!("{hash}/out/"));
        }
        let mentions = |bytes: &[u8]| mentions(bytes) || tail.as_ref().is_some_and(|t| memchr::memmem::find(bytes, t.as_bytes()).is_some());
        files.iter().all(|file| {
            let own = self.run.as_ref().is_some_and(|run| run.contains(file));
            let script = self.kind == UnitKind::BuildScript && file.file_stem().and_then(OsStr::to_str).is_some_and(|n| n.starts_with("build_script_") || n.starts_with("build-script-"));
            own || script || is_dep_info(file) || fs::read(file).is_ok_and(|bytes| !mentions(&bytes))
        })
    }

    /// Gives the copies of dep-info and of a script's output the paths of
    /// this worktree.
    fn rewrite_profile(
        &self,
        source_target: &Path,
        source_profile: &Path,
        staging_profile: &Path,
        foreign: &[Vec<u8>],
        dest_target: &Path,
    ) -> io::Result<()> {
        let Some(dest_str) = dest_target.to_str() else {
            return Err(io::Error::other("the path is not Unicode"));
        };
        let moved = |path: &Path| {
            path.strip_prefix(source_profile)
                .ok()
                .map(|rel| staging_profile.join(rel))
        };
        let replace = |path: &Path, from: &str, to: &str| -> io::Result<()> {
            let text = fs::read_to_string(path)?;
            if text.contains(from) {
                rewrite_file(path, text.replace(from, to).as_bytes())?;
            }
            Ok(())
        };
        if let Some([stdout, root]) = &self.run {
            let old = fs::read_to_string(root)?;
            let out = root
                .parent()
                .and_then(Path::parent)
                .filter(|_| root.parent().is_some_and(|p| p.ends_with("run")));
            let out = out.or(root.parent()).unwrap_or(source_target).join("out");
            let new = Path::new(dest_str).join(out.strip_prefix(source_target).map_err(io::Error::other)?);
            for file in [stdout, root].into_iter().filter_map(|f| moved(f)) {
                replace(&file, &old, &new.to_string_lossy())?;
            }
        }
        // Longest first: the target directory is below the checkout.
        for file in self.files().unwrap_or_default().iter().filter(|f| is_dep_info(f)) {
            let Some(file) = moved(file) else { continue };
            let text = fs::read_to_string(&file)?;
            let mut rewritten = text.clone();
            // The target directory is below the checkout; the canonical spelling of a
            // target reached through a link need not be named `target`.
            let target_spellings = foreign
                .iter()
                .rev()
                .filter_map(|p| std::str::from_utf8(p).ok())
                .filter(|p| p.ends_with("/target") || Path::new(*p) == source_target);
            for path in target_spellings {
                rewritten = replace_depinfo_dir(&rewritten, path, dest_str);
            }
            if rewritten != text {
                rewrite_file(&file, rewritten.as_bytes())?;
            }
        }
        Ok(())
    }
}

/// Replaces the staged regular file `path` with `data`, keeping its mode and
/// modification time. Never writes through a link: a sibling link copied
/// into the staging directory is refused rather than followed.
fn rewrite_file(path: &Path, data: &[u8]) -> io::Result<()> {
    use std::io::Write;
    let md = fs::symlink_metadata(path)?;
    if !md.is_file() {
        return Err(io::Error::other(format!("{} is not a regular file", path.display())));
    }
    let tmp = store::temp_sibling(path);
    let result = (|| {
        let mut file = File::options().write(true).create_new(true).open(&tmp)?;
        file.write_all(data)?;
        file.set_permissions(md.permissions())?;
        file.set_modified(md.modified()?)?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[derive(Default)]
struct Copied {
    bytes: u64,
    copied: u64,
    hardlinked: u64,
}

#[cfg(unix)]
fn running_as_root() -> bool {
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    unsafe { libc::geteuid() == 0 }
}

#[cfg(target_os = "macos")]
fn no_file_flags(md: &fs::Metadata) -> bool {
    std::os::macos::fs::MetadataExt::st_flags(md) == 0
}

#[cfg(all(unix, not(target_os = "macos")))]
fn no_file_flags(_md: &fs::Metadata) -> bool {
    true
}

#[allow(unreachable_patterns)] // On Linux, ENOTSUP == EOPNOTSUPP.
fn is_reflink_unsupported(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    matches!(
        err.raw_os_error(),
        Some(libc::EOPNOTSUPP | libc::ENOTSUP | libc::ENOSYS | libc::ENOTTY)
    )
}

#[cfg(target_os = "macos")]
fn try_reflink(src: &Path, dst: &Path) -> io::Result<()> {
    use std::ffi::{CString, c_char, c_int};
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn clonefile(src: *const c_char, dst: *const c_char, flags: u32) -> c_int;
    }
    const CLONE_NOFOLLOW: u32 = 0x0001;
    let s = CString::new(src.as_os_str().as_bytes())?;
    let d = CString::new(dst.as_os_str().as_bytes())?;
    // SAFETY: both pointers are valid NUL-terminated paths.
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), CLONE_NOFOLLOW) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn try_reflink(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let from = store::open_regular(src)?;
    let md = from.metadata()?;
    let modified = md.modified()?;
    let perms = md.permissions();
    let mut options = File::options();
    options.write(true).create_new(true);
    options.mode(perms.mode() & 0o777);
    let to = options.open(dst)?;
    // SAFETY: both descriptors stay open for the duration of the ioctl.
    let result = if unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) } == 0 {
        to.set_permissions(perms).and_then(|()| to.set_modified(modified))
    } else {
        Err(io::Error::last_os_error())
    };
    if result.is_err() {
        drop(to);
        let _ = fs::remove_file(dst);
    }
    result
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn try_reflink(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

/// Strict allowlist of seeded files eligible for read-only (`0444`)
/// hardlinking when CoW reflink is unavailable.
///
/// Only immutable library outputs (`.rlib`, `.forge-lto`, `.forge-c-ir`) of
/// non-build-script units (`UnitKind::Other`) are eligible:
/// - Classic Cargo layout: `<profile>/deps/<file>`
/// - Cargo per-unit layout: `<profile>/build/<pkg>/<hash>/out/<file>`
///
/// Mutable files (`.rmeta`, `.d`, `.fingerprint/**`, `fingerprint/**`,
/// `.forge-ids/**`, classic `build/<pkg>-<hash>/out/**`, build-script runs,
/// build-script binaries, executables, and incremental sessions) are never
/// hardlinked.
fn is_hardlink_eligible(profile: &Path, unit_kind: UnitKind, from: &Path) -> bool {
    if unit_kind != UnitKind::Other || !store::hardlink_eligible_path(from) {
        return false;
    }
    let Ok(rel) = from.strip_prefix(profile) else {
        return false;
    };
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(s) => parts.push(s),
            _ => return false,
        }
    }
    match parts.as_slice() {
        [dir, _file] => *dir == OsStr::new("deps"),
        [build, _pkg, _hash, out, _file] => {
            *build == OsStr::new("build") && *out == OsStr::new("out")
        }
        _ => false,
    }
}

/// Links `from` into `to` as a read-only (`0444`) hardlink on the same
/// filesystem (Unix non-root only), enforcing mode `0444` before linking so
/// neither worktree can silently mutate the shared inode in place.
/// Returns `Ok(false)` on any precondition failure so the caller falls back to
/// byte copy.
#[cfg(unix)]
fn try_hardlink_readonly(from: &Path, to: &Path, dst_parent_dev: u64) -> io::Result<bool> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if running_as_root() {
        return Ok(false);
    }
    // SAFETY: `geteuid` has no preconditions and always succeeds.
    let euid = unsafe { libc::geteuid() };
    let Ok(file) = store::open_regular(from) else {
        return Ok(false);
    };
    let Ok(md) = file.metadata() else {
        return Ok(false);
    };
    let cur_mode = md.permissions().mode() & 0o7777;
    if !md.is_file()
        || md.len() == 0
        || md.dev() != dst_parent_dev
        || md.uid() != euid
        || (cur_mode & 0o7111) != 0
        || !no_file_flags(&md)
    {
        return Ok(false);
    }
    let Ok(path_md) = fs::symlink_metadata(from) else {
        return Ok(false);
    };
    if !path_md.is_file() || path_md.dev() != md.dev() || path_md.ino() != md.ino() {
        return Ok(false);
    }
    let mut changed_mode = false;
    let orig_mode = cur_mode & 0o777;
    if cur_mode != 0o444 {
        // Never chmod an already-shared writable inode.
        if md.nlink() != 1 {
            return Ok(false);
        }
        if file.set_permissions(fs::Permissions::from_mode(0o444)).is_err() {
            return Ok(false);
        }
        changed_mode = true;
        let ok = file.metadata().is_ok_and(|after| {
            after.dev() == md.dev()
                && after.ino() == md.ino()
                && after.len() == md.len()
                && after.mtime() == md.mtime()
                && after.mtime_nsec() == md.mtime_nsec()
                && after.nlink() == 1
                && (after.permissions().mode() & 0o7777) == 0o444
        });
        if !ok {
            let _ = file.set_permissions(fs::Permissions::from_mode(orig_mode));
            return Ok(false);
        }
    }
    if fs::hard_link(from, to).is_err() {
        if changed_mode {
            let _ = file.set_permissions(fs::Permissions::from_mode(orig_mode));
        }
        return Ok(false);
    }
    let linked_ok = fs::symlink_metadata(to).is_ok_and(|lmd| {
        lmd.is_file()
            && lmd.dev() == md.dev()
            && lmd.ino() == md.ino()
            && (lmd.permissions().mode() & 0o7777) == 0o444
    });
    if !linked_ok {
        let _ = fs::remove_file(to);
        if changed_mode {
            let _ = file.set_permissions(fs::Permissions::from_mode(orig_mode));
        }
        return Ok(false);
    }
    Ok(true)
}

struct CopyState {
    mode: LinkMode,
    reflink_supported: HashMap<(u64, u64), bool>,
    total: Copied,
}

impl CopyState {
    fn new(mode: LinkMode) -> Self {
        Self {
            mode,
            reflink_supported: HashMap::new(),
            total: Copied::default(),
        }
    }

    fn copy_file_with(
        &mut self,
        from: &Path,
        to: &Path,
        md: &fs::Metadata,
        hardlink_eligible: bool,
        clone_fn: impl FnOnce(&Path, &Path) -> io::Result<()>,
    ) -> io::Result<Method> {
        use std::os::unix::fs::MetadataExt;
        let parent = to
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.exists() {
            fs::create_dir_all(parent)?;
        }
        let src_dev = md.dev();
        let dst_dev = fs::metadata(parent)?.dev();
        let same_fs = src_dev == dst_dev;

        // 1. Copy-on-write reflink first when supported on this filesystem pair.
        //    On Linux that takes a try even across devices: each btrfs subvolume
        //    is one, and those of one filesystem reflink.
        if self.mode == LinkMode::Auto
            && (same_fs || cfg!(target_os = "linux"))
            && self.reflink_supported.get(&(src_dev, dst_dev)) != Some(&false)
        {
            if !hardlink_eligible && self.reflink_supported.get(&(src_dev, dst_dev)) == Some(&true) {
                let method = store::with_parent(to, || store::clone_or_copy(from, to))?;
                if method == Method::Copy {
                    File::open(to)?.set_modified(md.modified()?)?;
                    self.total.copied += md.len();
                }
                self.total.bytes += md.len();
                return Ok(method);
            }
            match clone_fn(from, to) {
                Ok(()) => {
                    self.reflink_supported.insert((src_dev, dst_dev), true);
                    self.total.bytes += md.len();
                    return Ok(Method::Clone);
                }
                Err(e) => {
                    if is_reflink_unsupported(&e) || (!same_fs && e.raw_os_error() == Some(libc::EXDEV)) {
                        self.reflink_supported.insert((src_dev, dst_dev), false);
                    }
                }
            }
        }

        // 2. Non-reflink fallback: read-only `0444` hardlink on the same
        //    filesystem (Unix non-root only) for eligible immutable artifacts.
        if hardlink_eligible
            && self.mode != LinkMode::Copy
            && same_fs
            && try_hardlink_readonly(from, to, dst_dev)?
        {
            self.total.hardlinked += md.len();
            self.total.bytes += md.len();
            return Ok(Method::Hardlink);
        }

        // 3. Plain byte copy (preserves modification time).
        store::with_parent(to, || store::copy_new(from, to))?;
        File::open(to)?.set_modified(md.modified()?)?;
        self.total.copied += md.len();
        self.total.bytes += md.len();
        Ok(Method::Copy)
    }
}

fn copy_piece(
    from: &Path,
    to: &Path,
    profile: &Path,
    unit_kind: UnitKind,
    state: &mut CopyState,
) -> io::Result<()> {
    let md = fs::symlink_metadata(from)?;
    if md.is_dir() {
        fs::create_dir_all(to)?;
        for entry in fs::read_dir(from)? {
            let entry = entry?;
            copy_piece(&entry.path(), &to.join(entry.file_name()), profile, unit_kind, state)?;
        }
    } else if md.is_symlink() {
        let target = sibling_link(from).ok_or_else(|| io::Error::other("a link changed while it was copied"))?;
        store::with_parent(to, || std::os::unix::fs::symlink(&target, to))?;
    } else {
        let eligible = is_hardlink_eligible(profile, unit_kind, from);
        state.copy_file_with(from, to, &md, eligible, try_reflink)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_main_worktree_is_the_first_one_with_files() {
        let list = "worktree /src/main\nHEAD 1\nbranch refs/heads/main\n\nworktree /src/two words\nHEAD 2\ndetached\n";
        assert_eq!(main_worktree(list), Some("/src/main"));
        assert_eq!(main_worktree("worktree /src/repo.git\nbare\n\nworktree /src/a\nHEAD 1\n"), None);
    }

    #[test]
    fn unit_names_end_in_a_hash() {
        assert_eq!(hash_suffix("libfoo-bar-0123456789abcdef"), Some(("libfoo-bar", "0123456789abcdef")));
        assert_eq!(hash_suffix("foo-bar"), None);
        assert_eq!(hash_suffix("foo-0123456789abcdeg"), None);
    }

    /// A unit of Cargo's layout with a directory per unit.
    fn write_unit(target: &Path, package: &str, hash: &str, record: &str, sources: &[&str], object: &str) {
        let dir = target.join("debug/build").join(package).join(hash);
        fs::create_dir_all(dir.join("fingerprint")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        fs::write(dir.join("fingerprint").join(record), "0123").unwrap();
        fs::write(dir.join("fingerprint").join(format!("{record}.json")), "{}").unwrap();
        let deps: String = sources.iter().map(|s| format!("{s}:\n")).collect();
        fs::write(dir.join("out/x.d"), format!("{}/x.rlib: a\n\n{deps}# env-dep:OUT_DIR=/x:\n", dir.join("out").display())).unwrap();
        fs::write(dir.join("out/libx.rlib"), object).unwrap();
    }

    #[test]
    fn only_pinned_units_without_paths_can_move() {
        let target = store::test_dir("seed-units").canonicalize().unwrap().join("target");
        let home = [PathBuf::from("/cargo/registry/src")];
        let pinned = "/cargo/registry/src/index/dep-1.0/src/lib.rs";
        let generated = target.join("debug/build/dep/b/out/gen.rs");
        write_unit(&target, "dep", "a", "lib-dep", &[pinned, "/cargo/registry/src/index/dep-1.0/src/x/../data.der", generated.to_str().unwrap()], "code");
        write_unit(&target, "embeds", "a", "lib-embeds", &[pinned], &format!("code {} code", target.display()));
        write_unit(&target, "member", "a", "lib-member", &["src/lib.rs"], "code");
        write_unit(&target, "escapes", "a", "lib-escapes", &["/cargo/registry/src/../../../work/lib.rs"], "code");
        write_unit(&target, "mixed", "a", "lib-mixed", &[pinned, "/elsewhere/lib.rs"], "code");
        write_unit(&target, "empty", "a", "lib-empty", &[], "code");
        write_unit(&target, "unfinished", "a", "lib-unfinished", &[pinned], "code");
        fs::write(target.join("debug/build/unfinished/a/fingerprint/lib-unfinished"), "").unwrap();
        write_unit(&target, "linked", "a", "lib-linked", &[pinned], "code");
        std::os::unix::fs::symlink(&target, target.join("debug/build/linked/a/out/link")).unwrap();
        let foreign = [target.to_str().unwrap().as_bytes().to_vec()];
        let found: HashMap<String, (State, bool)> = profiles(&target)
            .iter()
            .flat_map(|p| units(p))
            .map(|u| (u.package.clone(), (u.state(&target, &home), u.relocatable(&foreign))))
            .collect();
        assert_eq!(found["dep"], (State::Pinned, true));
        assert_eq!(found["embeds"], (State::Pinned, false));
        for package in ["member", "escapes", "mixed"] {
            assert_eq!(found[package].0, State::Local, "{package}");
        }
        for package in ["empty", "linked"] {
            assert_eq!(found[package].0, State::Unknown, "{package}");
        }
        assert!(!found.contains_key("unfinished"));
        fs::remove_dir_all(target.parent().unwrap()).unwrap();
    }

    #[test]
    fn linked_directories_and_staged_links_are_not_followed() {
        let root = store::test_dir("seed-links").canonicalize().unwrap();
        let target = root.join("target");
        let outside = root.join("outside");
        let hash = "0123456789abcdef";
        // A profile whose `deps` and `.fingerprint` lead out of the target.
        fs::create_dir_all(outside.join(format!("dep-{hash}"))).unwrap();
        fs::write(outside.join(format!("dep-{hash}/lib-dep")), "01").unwrap();
        fs::write(outside.join(format!("dep-{hash}/lib-dep.json")), "{}").unwrap();
        fs::write(outside.join(format!("libdep-{hash}.rlib")), "secret").unwrap();
        let profile = target.join("debug");
        fs::create_dir_all(&profile).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join("deps")).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join(".fingerprint")).unwrap();
        std::os::unix::fs::symlink(&outside, profile.join("build")).unwrap();
        assert!(units(&profile).is_empty());

        // Rewriting a staged file never writes through a link.
        let victim = root.join("victim.d");
        fs::write(&victim, "keep").unwrap();
        let staged = root.join("staged.d");
        std::os::unix::fs::symlink(&victim, &staged).unwrap();
        assert!(rewrite_file(&staged, b"changed").is_err());
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
        // A regular file is replaced, keeping its mode and modification time.
        let plain = root.join("plain.d");
        fs::write(&plain, "old").unwrap();
        let stamp = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        File::options().write(true).open(&plain).unwrap().set_modified(stamp).unwrap();
        rewrite_file(&plain, b"new").unwrap();
        assert_eq!(fs::read_to_string(&plain).unwrap(), "new");
        assert_eq!(fs::metadata(&plain).unwrap().modified().unwrap(), stamp);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_older_layout_groups_files_by_hash() {
        let target = store::test_dir("seed-classic").canonicalize().unwrap().join("target");
        let profile = target.join("release");
        let hash = "0123456789abcdef";
        for (file, text) in [
            (format!(".fingerprint/dep-{hash}/lib-dep"), "01"),
            (format!(".fingerprint/dep-{hash}/lib-dep.json"), "{}"),
            (format!("deps/dep-{hash}.d"), "x\n/cargo/registry/src/i/dep/src/lib.rs:\n"),
            (format!("deps/libdep-{hash}.rlib"), "code"),
            (format!("deps/.forge-ids/libdep-{hash}.rlib"), "2"),
            ("deps/libother-fedcba9876543210.rlib".into(), "code"),
        ] {
            let path = profile.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        let found = units(&profile);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].pieces.len(), 4);
        assert_eq!(found[0].state(&target, &[PathBuf::from("/cargo/registry/src")]), State::Pinned);
        fs::remove_dir_all(target.parent().unwrap()).unwrap();
    }

    #[test]
    fn dep_info_paths_are_rewritten_with_their_escaping() {
        let root = store::test_dir("seed-spaces").canonicalize().unwrap();
        let target = root.join("old dir/target");
        let dest = root.join("new dir/target");
        let staging = root.join("staging");
        let file = target.join("debug/deps/x.d");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::create_dir_all(staging.join("debug/deps")).unwrap();
        let escaped = |p: &Path| p.display().to_string().replace(' ', "\\ ");
        let text = format!(
            "{}/debug/deps/x.rmeta: {}/gen.rs src/a.rs\n\n{}/gen.rs:\n# env-dep:GENERATED={}/generated.h\n",
            target.display(),
            escaped(&target),
            escaped(&target),
            target.display()
        );
        fs::write(&file, &text).unwrap();
        fs::copy(&file, staging.join("debug/deps/x.d")).unwrap();
        let unit = Unit { package: "dep".into(), kind: UnitKind::Other, profile: target.join("debug"), pieces: vec![target.join("debug/deps")], run: None };
        let foreign = [target.to_str().unwrap().as_bytes().to_vec()];
        unit.rewrite_profile(&target, &target.join("debug"), &staging.join("debug"), &foreign, &dest).unwrap();
        let expected = format!(
            "{}/debug/deps/x.rmeta: {}/gen.rs src/a.rs\n\n{}/gen.rs:\n# env-dep:GENERATED={}/generated.h\n",
            dest.display(),
            escaped(&dest),
            escaped(&dest),
            dest.display()
        );
        assert_eq!(fs::read_to_string(staging.join("debug/deps/x.d")).unwrap(), expected);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn dep_info_names_the_target_by_its_canonical_path() {
        let root = store::test_dir("seed-real-target").canonicalize().unwrap();
        // A target reached through a link: its canonical path is not named `target`.
        let target = root.join("cache dir");
        let dest = root.join("new dir/target");
        let staging = root.join("staging");
        let file = target.join("debug/deps/x.d");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::create_dir_all(staging.join("debug/deps")).unwrap();
        let escaped = |p: &Path| p.display().to_string().replace(' ', "\\ ");
        let text = format!(
            "{}/debug/deps/x.rmeta: {}/gen.rs src/a.rs\n\n{}/gen.rs:\n",
            target.display(),
            escaped(&target),
            escaped(&target)
        );
        fs::write(&file, &text).unwrap();
        fs::copy(&file, staging.join("debug/deps/x.d")).unwrap();
        let unit = Unit { package: "dep".into(), kind: UnitKind::Other, profile: target.join("debug"), pieces: vec![target.join("debug/deps")], run: None };
        let foreign = [target.to_str().unwrap().as_bytes().to_vec()];
        unit.rewrite_profile(&target, &target.join("debug"), &staging.join("debug"), &foreign, &dest).unwrap();
        let expected = format!(
            "{}/debug/deps/x.rmeta: {}/gen.rs src/a.rs\n\n{}/gen.rs:\n",
            dest.display(),
            escaped(&dest),
            escaped(&dest)
        );
        assert_eq!(fs::read_to_string(staging.join("debug/deps/x.d")).unwrap(), expected);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_seed_env_parsing() {
        assert!(auto_seed_enabled(None));
        for on in ["", "1", "true", "TRUE", "on", "yes", "  1  ", "auto"] {
            assert!(auto_seed_enabled(Some(OsStr::new(on))), "expected enabled for {on:?}");
        }
        for off in ["0", "false", "FALSE", "False", "off", "OFF", "no", "NO", "  0  ", "\tfalse\n"] {
            assert!(!auto_seed_enabled(Some(OsStr::new(off))), "expected disabled for {off:?}");
        }
    }

    #[test]
    fn auto_seed_subcommand_selection() {
        for sub in ["build", "b", "test", "t", "check", "c", "run", "r"] {
            assert!(is_auto_seed_subcommand(Some(sub)), "{sub}");
        }
        for sub in ["clean", "metadata", "install", "clippy", "doc", "bench", "fmt"] {
            assert!(!is_auto_seed_subcommand(Some(sub)), "{sub}");
        }
        assert!(!is_auto_seed_subcommand(None));
    }

    #[test]
    fn secondary_worktree_detection_distinguishes_worktree_main_submodule_bare_and_nongit() {
        let root = store::test_dir("seed-detect").canonicalize().unwrap();

        // 1. Non-git directory.
        let nongit = root.join("nongit/nested");
        fs::create_dir_all(&nongit).unwrap();
        assert_eq!(detect_secondary_worktree(&nongit), None);

        // 2. Main repository (`.git` is a directory).
        let main = root.join("main");
        fs::create_dir_all(main.join(".git/worktrees/wt1")).unwrap();
        fs::create_dir_all(main.join(".git/worktrees/wt2")).unwrap();
        fs::create_dir_all(main.join(".git/modules/sub")).unwrap();
        fs::write(main.join(".git/config"), "[core]\n\trepositoryformatversion = 0\n\tbare = false\n").unwrap();
        fs::write(main.join(".git/worktrees/wt1/commondir"), "../..\n").unwrap();
        fs::write(main.join(".git/worktrees/wt2/commondir"), "../..\n").unwrap();
        fs::create_dir_all(main.join("crates/app")).unwrap();
        assert_eq!(detect_secondary_worktree(&main), None);
        assert_eq!(detect_secondary_worktree(&main.join("crates/app")), None);

        // 3. Secondary worktree with absolute `gitdir: .../worktrees/...`.
        let wt1 = root.join("wt1");
        fs::create_dir_all(wt1.join("crates/app")).unwrap();
        fs::write(wt1.join(".git"), format!("gitdir: {}\n", main.join(".git/worktrees/wt1").display())).unwrap();
        let detected = detect_secondary_worktree(&wt1.join("crates/app")).expect("expected secondary worktree");
        assert_eq!(detected.worktree_root, wt1);
        assert_eq!(detected.main_worktree, main);

        // 4. Secondary worktree with relative `gitdir: ../main/.git/worktrees/wt2`.
        let wt2 = root.join("wt2");
        fs::create_dir_all(&wt2).unwrap();
        fs::write(wt2.join(".git"), "gitdir: ../main/.git/worktrees/wt2\n").unwrap();
        let detected2 = detect_secondary_worktree(&wt2).expect("expected relative secondary worktree");
        assert_eq!(detected2.worktree_root, wt2);
        assert_eq!(detected2.main_worktree, main);

        // 5. Submodule (`.git` file pointing to `.git/modules/...`) is NOT a secondary worktree.
        let sub = root.join("sub");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join(".git"), format!("gitdir: {}\n", main.join(".git/modules/sub").display())).unwrap();
        assert_eq!(detect_secondary_worktree(&sub), None);

        // 6. Bare repository worktree is NOT auto-seeded.
        let bare = root.join("repo.git");
        fs::create_dir_all(bare.join("worktrees/wt-bare")).unwrap();
        fs::write(bare.join("config"), "[core]\n\tbare = true\n").unwrap();
        fs::write(bare.join("worktrees/wt-bare/commondir"), "../..\n").unwrap();
        let wt_bare = root.join("wt-bare");
        fs::create_dir_all(&wt_bare).unwrap();
        fs::write(wt_bare.join(".git"), format!("gitdir: {}\n", bare.join("worktrees/wt-bare").display())).unwrap();
        assert_eq!(detect_secondary_worktree(&wt_bare), None);

        // 7. Symlinked `.git` entry fails safe to None.
        let sym = root.join("sym");
        fs::create_dir_all(&sym).unwrap();
        std::os::unix::fs::symlink(wt1.join(".git"), sym.join(".git")).unwrap();
        assert_eq!(detect_secondary_worktree(&sym), None);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn targets_overlap_catches_equal_ancestor_descendant_and_symlinks() {
        let root = store::test_dir("seed-overlap").canonicalize().unwrap();
        let main_target = root.join("main/target");
        fs::create_dir_all(&main_target).unwrap();
        let link_to_main = root.join("link-main");
        std::os::unix::fs::symlink(root.join("main"), &link_to_main).unwrap();

        let source_real = main_target.canonicalize().unwrap();
        assert!(targets_overlap(&store::canonicalize_existing_prefix(&main_target), &source_real));
        assert!(targets_overlap(&store::canonicalize_existing_prefix(&main_target.join("nested")), &source_real));
        assert!(targets_overlap(&store::canonicalize_existing_prefix(&root.join("main")), &source_real));
        assert!(targets_overlap(&store::canonicalize_existing_prefix(&link_to_main.join("target")), &source_real));
        assert!(targets_overlap(&store::canonicalize_existing_prefix(&link_to_main.join("target/sub")), &source_real));
        assert!(!targets_overlap(&store::canonicalize_existing_prefix(&root.join("two/target")), &source_real));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hardlink_eligibility_matches_only_immutable_library_artifacts() {
        let prof = Path::new("/ws/target/debug");
        // Eligible classic layout artifacts.
        for path in [
            prof.join("deps/libdep-0123456789abcdef.rlib"),
            prof.join("deps/libdep-0123456789abcdef.forge-lto"),
            prof.join("deps/libdep-0123456789abcdef.forge-c-ir"),
            // Eligible Cargo per-unit layout artifacts (UnitKind::Other only).
            prof.join("build/dep/0123456789abcdef/out/libdep-0123456789abcdef.rlib"),
            prof.join("build/dep/0123456789abcdef/out/libdep-0123456789abcdef.forge-lto"),
            prof.join("build/dep/0123456789abcdef/out/libdep-0123456789abcdef.forge-c-ir"),
        ] {
            assert!(is_hardlink_eligible(prof, UnitKind::Other, &path), "expected eligible: {}", path.display());
            assert!(!is_hardlink_eligible(prof, UnitKind::Run, &path), "Run must never hardlink: {}", path.display());
            assert!(!is_hardlink_eligible(prof, UnitKind::BuildScript, &path), "BuildScript must never hardlink: {}", path.display());
        }
        // Ineligible mutable files (even if carrying `.rlib` in a mutable subdir).
        for path in [
            prof.join("deps/libdep-0123456789abcdef.rmeta"),
            prof.join("deps/dep-0123456789abcdef.d"),
            prof.join("deps/libproc-0123456789abcdef.so"),
            prof.join("deps/libproc-0123456789abcdef.dylib"),
            prof.join("deps/app-0123456789abcdef"),
            prof.join("deps/.forge-ids/libdep-0123456789abcdef.rlib"),
            prof.join(".fingerprint/dep-0123456789abcdef/lib-dep"),
            prof.join(".fingerprint/dep-0123456789abcdef/fake.rlib"),
            prof.join("build/dep-0123456789abcdef/out/gen.rlib"),
            prof.join("build/dep/0123456789abcdef/fingerprint/lib-dep.rlib"),
            prof.join("build/dep/0123456789abcdef/out/.forge-ids/libdep-0123456789abcdef.rlib"),
            prof.join("build/dep/0123456789abcdef/out/libdep-0123456789abcdef.rmeta"),
            prof.join("build/dep/0123456789abcdef/out/dep-0123456789abcdef.d"),
            prof.join("incremental/dep/s-123/query-cache.bin"),
        ] {
            assert!(!is_hardlink_eligible(prof, UnitKind::Other, &path), "expected ineligible: {}", path.display());
        }
    }

    #[test]
    fn non_reflink_fallback_hardlinks_immutable_0444_and_copies_mutable() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if running_as_root() {
            return;
        }
        let root = store::test_dir("seed-hardlink-fallback").canonicalize().unwrap();
        let src_prof = root.join("main/target/debug");
        let dst_prof = root.join("two/target/debug");
        let stamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);

        let mk = |rel: &str, data: &[u8], mode: u32| -> PathBuf {
            let p = src_prof.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, data).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
            File::open(&p).unwrap().set_modified(stamp).unwrap();
            p
        };

        let immutable = [
            mk("deps/libdep-0123456789abcdef.rlib", b"rlib-payload", 0o644),
            mk("deps/libdep-0123456789abcdef.forge-lto", b"lto-payload", 0o644),
            mk("deps/libdep-0123456789abcdef.forge-c-ir", b"cir-payload", 0o644),
            mk("build/dep/0123456789abcdef/out/libdep-0123456789abcdef.rlib", b"per-unit-rlib", 0o644),
        ];
        let mutable = [
            mk("deps/libdep-0123456789abcdef.rmeta", b"rmeta-payload", 0o644),
            mk("deps/dep-0123456789abcdef.d", b"dep-info", 0o644),
            mk("deps/.forge-ids/libdep-0123456789abcdef.rlib", b"stamp", 0o644),
            mk(".fingerprint/dep-0123456789abcdef/lib-dep", b"fp", 0o644),
            mk("build/dep-0123456789abcdef/out/gen.rs", b"pub fn v() -> i32 { 1 }", 0o644),
            mk("deps/app-0123456789abcdef", b"elf-bin", 0o755),
        ];

        // Force non-reflink (`EOPNOTSUPP`) deterministically regardless of host FS.
        let mut clone_probes = 0usize;
        let mut state = CopyState::new(LinkMode::Auto);
        for src in &immutable {
            let rel = src.strip_prefix(&src_prof).unwrap();
            let dst = dst_prof.join(rel);
            let md = fs::symlink_metadata(src).unwrap();
            let method = state
                .copy_file_with(src, &dst, &md, is_hardlink_eligible(&src_prof, UnitKind::Other, src), |_, _| {
                    clone_probes += 1;
                    Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP))
                })
                .unwrap();
            assert_eq!(method, Method::Hardlink, "expected hardlink for {}", rel.display());
            let smd = fs::symlink_metadata(src).unwrap();
            let dmd = fs::symlink_metadata(&dst).unwrap();
            assert_eq!(smd.ino(), dmd.ino(), "expected shared inode for {}", rel.display());
            assert_eq!(smd.permissions().mode() & 0o777, 0o444);
            assert_eq!(dmd.permissions().mode() & 0o777, 0o444);
            assert_eq!(dmd.modified().unwrap(), stamp);
            assert_eq!(
                File::options().write(true).open(&dst).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied,
                "0444 hardlink must block in-place writes"
            );
        }
        for src in &mutable {
            let rel = src.strip_prefix(&src_prof).unwrap();
            let dst = dst_prof.join(rel);
            let md = fs::symlink_metadata(src).unwrap();
            let method = state
                .copy_file_with(src, &dst, &md, is_hardlink_eligible(&src_prof, UnitKind::Other, src), |_, _| {
                    clone_probes += 1;
                    Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP))
                })
                .unwrap();
            assert_eq!(method, Method::Copy, "mutable file must be copied: {}", rel.display());
            let smd = fs::symlink_metadata(src).unwrap();
            let dmd = fs::symlink_metadata(&dst).unwrap();
            assert_ne!(smd.ino(), dmd.ino(), "mutable file must have distinct inode: {}", rel.display());
            assert_eq!(dmd.modified().unwrap(), stamp);
        }
        // Only the very first file should probe reflink; subsequent files hit the per-dev cache.
        assert_eq!(clone_probes, 1, "expected 1 reflink probe, got {clone_probes}");
        assert!(state.total.hardlinked > 0 && state.total.copied > 0);

        // Edge safety checks:
        // 1. Already-shared writable inode (`nlink == 2`, mode `0644`) must NOT be chmodded; falls back to Copy.
        let shared_writable = mk("deps/libshared-0123456789abcdef.rlib", b"shared-w", 0o644);
        let peer_link = root.join("peer-writable");
        fs::hard_link(&shared_writable, &peer_link).unwrap();
        let dst_sw = dst_prof.join("deps/libshared-0123456789abcdef.rlib");
        let md_sw = fs::symlink_metadata(&shared_writable).unwrap();
        let m = state
            .copy_file_with(&shared_writable, &dst_sw, &md_sw, true, |_, _| Err(io::ErrorKind::Unsupported.into()))
            .unwrap();
        assert_eq!(m, Method::Copy);
        assert_eq!(fs::symlink_metadata(&shared_writable).unwrap().permissions().mode() & 0o777, 0o644);
        assert_ne!(fs::symlink_metadata(&shared_writable).unwrap().ino(), fs::symlink_metadata(&dst_sw).unwrap().ino());

        // 2. Already-shared read-only `0444` inode (`nlink == 2`) IS safely hardlinked (`nlink == 3`).
        let shared_ro = mk("deps/libsharedro-0123456789abcdef.rlib", b"shared-ro", 0o444);
        let peer_ro = root.join("peer-ro");
        fs::hard_link(&shared_ro, &peer_ro).unwrap();
        let dst_sro = dst_prof.join("deps/libsharedro-0123456789abcdef.rlib");
        let md_sro = fs::symlink_metadata(&shared_ro).unwrap();
        let m = state
            .copy_file_with(&shared_ro, &dst_sro, &md_sro, true, |_, _| Err(io::ErrorKind::Unsupported.into()))
            .unwrap();
        assert_eq!(m, Method::Hardlink);
        assert_eq!(fs::symlink_metadata(&shared_ro).unwrap().ino(), fs::symlink_metadata(&dst_sro).unwrap().ino());
        assert_eq!(fs::symlink_metadata(&dst_sro).unwrap().nlink(), 3);

        // 3. Executable or zero-byte `.rlib` falls back to Copy.
        let exec_rlib = mk("deps/libexec-0123456789abcdef.rlib", b"exec", 0o755);
        let zero_rlib = mk("deps/libzero-0123456789abcdef.rlib", b"", 0o644);
        for src in [exec_rlib, zero_rlib] {
            let rel = src.strip_prefix(&src_prof).unwrap();
            let dst = dst_prof.join(rel);
            let md = fs::symlink_metadata(&src).unwrap();
            let m = state
                .copy_file_with(&src, &dst, &md, true, |_, _| Err(io::ErrorKind::Unsupported.into()))
                .unwrap();
            assert_eq!(m, Method::Copy);
        }

        // 4. `LinkMode::Copy` forces byte copy even for eligible immutable artifacts.
        let copy_only_src = mk("deps/libcopyonly-0123456789abcdef.rlib", b"copy-only", 0o644);
        let copy_only_dst = dst_prof.join("deps/libcopyonly-0123456789abcdef.rlib");
        let mut copy_mode = CopyState::new(LinkMode::Copy);
        let m = copy_mode
            .copy_file_with(&copy_only_src, &copy_only_dst, &fs::symlink_metadata(&copy_only_src).unwrap(), true, |_, _| {
                panic!("LinkMode::Copy must not attempt reflink")
            })
            .unwrap();
        assert_eq!(m, Method::Copy);
        assert_eq!(fs::symlink_metadata(&copy_only_src).unwrap().permissions().mode() & 0o777, 0o644);
        assert_ne!(fs::symlink_metadata(&copy_only_src).unwrap().ino(), fs::symlink_metadata(&copy_only_dst).unwrap().ino());

        // 5. When reflink succeeds, CoW clone takes priority and does NOT chmod source to 0444.
        let cow_src = mk("deps/libcow-0123456789abcdef.rlib", b"cow-payload", 0o644);
        let cow_dst = dst_prof.join("deps/libcow-0123456789abcdef.rlib");
        let mut cow_state = CopyState::new(LinkMode::Auto);
        let m = cow_state
            .copy_file_with(&cow_src, &cow_dst, &fs::symlink_metadata(&cow_src).unwrap(), true, |s, d| {
                fs::copy(s, d)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(m, Method::Clone);
        assert_eq!(fs::symlink_metadata(&cow_src).unwrap().permissions().mode() & 0o777, 0o644);

        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn seeding_tries_a_reflink_between_filesystems_once() {
        let Some(other) = store::test_dir_elsewhere("seed-two-filesystems") else { return };
        let root = store::test_dir("seed-two-filesystems");
        let files = ["deps/liba.rlib", "deps/libb.rlib", "deps/libc.rlib"].map(|rel| {
            let from = root.join(rel);
            fs::create_dir_all(from.parent().unwrap()).unwrap();
            fs::write(&from, rel).unwrap();
            (from, rel)
        });
        let seed = |state: &mut CopyState, to: &Path, clone: &mut dyn FnMut(&Path, &Path) -> io::Result<()>| {
            for (from, rel) in &files {
                let to = to.join(rel);
                state.copy_file_with(from, &to, &fs::symlink_metadata(from).unwrap(), true, &mut *clone).unwrap();
                assert_eq!(fs::read(&to).unwrap(), rel.as_bytes());
            }
        };
        // Hard links do not cross filesystems either: all are copied.
        let (mut state, mut tries) = (CopyState::new(LinkMode::Auto), 0);
        seed(&mut state, &other.join("copied"), &mut |from, to| {
            tries += 1;
            try_reflink(from, to)
        });
        assert_eq!(tries, 1);
        assert!(state.total.copied > 0 && state.total.copied == state.total.bytes);
        // The subvolumes of one btrfs have different devices too, and clone.
        let (mut state, mut tries) = (CopyState::new(LinkMode::Auto), 0);
        seed(&mut state, &other.join("cloned"), &mut |from, to| {
            tries += 1;
            fs::copy(from, to).map(|_| ())
        });
        assert_eq!(tries, files.len());
        assert!(state.total.bytes > 0 && state.total.copied == 0);
        fs::remove_dir_all(other).unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_seed_lock_timeout_identifies_the_busy_target() {
        let root = store::test_dir("seed-lock");
        let locks = root.join("locks");
        let target = root.join("target");
        let guard = acquire_auto_seed_lock(&locks, &target, Duration::ZERO).unwrap();
        let err = acquire_auto_seed_lock(&locks, &target, Duration::from_millis(1)).unwrap_err();
        assert!(err.contains("timed out after 1ms"), "{err}");
        assert!(err.contains(&target.display().to_string()), "{err}");
        drop(guard);
        assert!(acquire_auto_seed_lock(&locks, &target, Duration::ZERO).is_ok());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_seed_profiles_seeds_empty_skips_populated_and_protects_shared_target() {
        let root = store::test_dir("seed-auto-unit").canonicalize().unwrap();
        let main = root.join("main");
        let wt = root.join("two");
        let store_root = root.join("forge-home/store");
        let lock_dir = root.join("forge-home/locks");
        fs::create_dir_all(&main).unwrap();
        fs::create_dir_all(&wt).unwrap();
        let sec = SecondaryWorktree { worktree_root: wt.clone(), main_worktree: main.clone() };
        let seed = |target: &Path, profile: &str| {
            auto_seed_profiles(&sec, &wt, target, &[target.join(profile)], &lock_dir, Some(&store_root)).unwrap()
        };

        // Missing main/target -> Ok(None), does not create wt/target.
        let dest_target = wt.join("target");
        let dest_debug = dest_target.join("debug");
        assert_eq!(seed(&dest_target, "debug"), None);
        assert!(!dest_target.exists());

        // Populate main/target/debug with a pinned unit whose source lives in our cargo home.
        let home = cargo_homes().into_iter().next().unwrap();
        let pinned_src = home.join("index/dep-1.0/src/lib.rs");
        write_unit(
            &main.join("target"),
            "dep",
            "0123456789abcdef",
            "lib-dep",
            &[pinned_src.to_str().unwrap()],
            "rlib-bytes",
        );

        // Self-seed protection when dest_target == main/target.
        assert_eq!(seed(&main.join("target"), "release"), None);

        // Empty pre-existing `wt/target/debug` triggers auto-seed.
        fs::create_dir_all(&dest_debug).unwrap();
        let seeded = seed(&dest_target, "debug").expect("expected auto-seed to run on empty profile dir");
        assert!(seeded.contains("seeded 1 of 1 units"), "{seeded}");
        assert!(dest_debug.join(front::SEEDED_MARKER).is_file());
        assert!(dest_target.join("CACHEDIR.TAG").is_file());

        // Already populated `wt/target/debug` is skipped cleanly.
        assert_eq!(seed(&dest_target, "debug"), None);

        fs::remove_dir_all(root).unwrap();
    }
}
