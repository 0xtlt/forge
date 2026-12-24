//! `forge watch`: re-run forge or shell commands when watched files change.
//! Uses FSEvents (macOS), inotify (Linux), or ReadDirectoryChangesW (Windows)
//! as wake-ups over snapshot diffs, with timed polling as fallback/safety net.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use crate::child;

const STOP_GRACE: Duration = Duration::from_secs(3);

const HELP: &str = "\
forge watch: run forge commands again when the sources change

usage: forge watch [options] [-- <forge args>]
  -x, --exec <CMD>       forge command to run (default: check); several run in order and
                         stop at the first that fails: -x check -x test -x \"run -- --port 1\"
  -s, --shell <CMD>      shell command to run, in order with the -x ones
  -w, --watch <PATH>     file or directory to watch (default: the workspace)
  -i, --ignore <GLOB>    ignore these paths, like a .gitignore line: \"*.snap\", docs, gen/**
      --debounce-ms <N>  run once nothing changed for N ms (default 150)
  -c, --clear            clear the screen before each run
      --postpone         wait for the first change before the first run
      --once             stop after the first complete run, with its exit code
      --poll             scan on a timer instead of FSEvents / inotify / ReadDirectoryChangesW
      --no-vcs-ignores   do not read the .gitignore of the watched directories
  -- <forge args>        one more command, given as is: forge watch -- test -p app -- --nocapture

always ignored: target directories (anything with a CACHEDIR.TAG), .git, .hg, .svn, .jj,
.forge, node_modules, and the temporary files of editors. A command that writes into the
watched tree (a report, generated code) starts itself again: ignore what it writes with -i.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    Forge(Vec<String>),
    Shell(String),
}

impl Step {
    fn label(&self) -> String {
        match self {
            Step::Forge(args) => format!("forge {}", args.join(" ")),
            Step::Shell(text) => text.clone(),
        }
    }

    fn command(&self, forge: &Path) -> Command {
        let mut cmd = match self {
            Step::Forge(args) => {
                let mut c = Command::new(forge);
                c.args(args);
                c
            }
            Step::Shell(text) => {
                let (sh, flag) = if cfg!(windows) { ("cmd", "/C") } else { ("sh", "-c") };
                let mut c = Command::new(sh);
                c.args([flag, text]);
                c
            }
        };
        // Background process group (`child::Group`): cannot read the terminal.
        cmd.stdin(Stdio::null());
        cmd
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    pub steps: Vec<Step>,
    pub roots: Vec<PathBuf>,
    pub ignores: Vec<String>,
    pub debounce: Duration,
    pub clear: bool,
    pub postpone: bool,
    pub once: bool,
    pub poll: bool,
    pub vcs_ignores: bool,
    pub help: bool,
}

/// Shell-style word splitting (whitespace, single/double quotes, backslashes).
pub fn split_words(text: &str) -> Result<Vec<String>, String> {
    let (mut words, mut word, mut started) = (Vec::new(), String::new(), false);
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            if started {
                words.push(std::mem::take(&mut word));
                started = false;
            }
            continue;
        }
        started = true;
        match c {
            '\'' => loop {
                match chars.next().ok_or_else(|| format!("unbalanced ' in `{text}`"))? {
                    '\'' => break,
                    c => word.push(c),
                }
            },
            '"' => loop {
                match chars.next().ok_or_else(|| format!("unbalanced \" in `{text}`"))? {
                    '"' => break,
                    '\\' => match chars.next().ok_or_else(|| format!("unbalanced \" in `{text}`"))? {
                        c @ ('"' | '\\' | '$' | '`') => word.push(c),
                        c => word.extend(['\\', c]),
                    },
                    c => word.push(c),
                }
            },
            '\\' => word.push(chars.next().ok_or_else(|| format!("`{text}` ends with a backslash"))?),
            c => word.push(c),
        }
    }
    if started {
        words.push(word);
    }
    Ok(words)
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
        _ if arg.len() > 2 && arg.is_char_boundary(2) && arg.starts_with('-') && !arg.starts_with("--") => (&arg[..2], Some(&arg[2..])),
        _ => (arg, None),
    }
}

fn is_watch_option(arg: &str) -> bool {
    matches!(
        split_flag(arg).0,
        "--" | "-x" | "--exec" | "-s" | "--shell" | "-w" | "--watch" | "-i" | "--ignore" | "--debounce-ms" | "-c" | "--clear" | "--postpone" | "--once" | "--poll" | "--no-vcs-ignores" | "-h" | "--help"
    )
}

pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        steps: Vec::new(),
        roots: Vec::new(),
        ignores: Vec::new(),
        debounce: Duration::from_millis(150),
        clear: false,
        postpone: false,
        once: false,
        poll: std::env::var_os("FORGE_WATCH_POLL").is_some_and(|v| v != "0"),
        vcs_ignores: true,
        help: false,
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        if arg == "--" {
            if i < args.len() {
                o.steps.push(Step::Forge(args[i..].to_vec()));
            }
            break;
        }
        let (flag, attached) = split_flag(arg);
        let mut value = || match attached {
            Some(v) => Ok(v.to_string()),
            // Refuse watch's own options as separate values; attached forms accept any value.
            None => match args.get(i) {
                Some(next) if is_watch_option(next) => Err(format!("{flag} needs a value: `{next}` is an option of forge watch")),
                Some(next) => {
                    i += 1;
                    Ok(next.clone())
                }
                None => Err(format!("{flag} needs a value")),
            },
        };
        match flag {
            "-x" | "--exec" => {
                let words = split_words(&value()?)?;
                if words.is_empty() {
                    return Err("-x needs a command".into());
                }
                let skip = matches!(words[0].as_str(), "cargo" | "forge") as usize;
                o.steps.push(Step::Forge(words[skip..].to_vec()));
            }
            "-s" | "--shell" => o.steps.push(Step::Shell(value()?)),
            "-w" | "--watch" => o.roots.push(PathBuf::from(value()?)),
            "-i" | "--ignore" => o.ignores.push(value()?),
            "--debounce-ms" => {
                let text = value()?;
                o.debounce = Duration::from_millis(text.parse().map_err(|_| format!("--debounce-ms: `{text}` is not a number of milliseconds"))?);
            }
            "-c" | "--clear" if attached.is_none() => o.clear = true,
            "--postpone" if attached.is_none() => o.postpone = true,
            "--once" if attached.is_none() => o.once = true,
            "--poll" if attached.is_none() => o.poll = true,
            "--no-vcs-ignores" if attached.is_none() => o.vcs_ignores = false,
            "-h" | "--help" if attached.is_none() => o.help = true,
            _ => return Err(format!("unknown option `{arg}` (see forge watch --help)")),
        }
    }
    if o.steps.is_empty() {
        o.steps.push(Step::Forge(vec!["check".into()]));
    }
    Ok(o)
}

pub fn glob(pattern: &[u8], text: &[u8]) -> bool {
    crate::util::glob_git(pattern, text)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    glob: String,
    negated: bool,
    dir_only: bool,
    anchored: bool,
}

impl Rule {
    fn parse(line: &str) -> Option<Rule> {
        let mut line = line.strip_suffix('\r').unwrap_or(line);
        while let Some(rest) = line.strip_suffix(' ') {
            if (rest.len() - rest.trim_end_matches('\\').len()) % 2 == 1 {
                break;
            }
            line = rest;
        }
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let (negated, line) = line.strip_prefix('!').map_or((false, line), |r| (true, r));
        let (dir_only, line) = line.strip_suffix('/').map_or((false, line), |r| (true, r));
        let anchored = line.contains('/');
        let glob = line.strip_prefix('/').unwrap_or(line).to_string();
        (!glob.is_empty()).then_some(Rule { glob, negated, dir_only, anchored })
    }

    fn matches(&self, rel: &str, name: &str, is_dir: bool) -> bool {
        (is_dir || !self.dir_only) && glob(self.glob.as_bytes(), if self.anchored { rel } else { name }.as_bytes())
    }
}

fn temporary(name: &str) -> bool {
    let swap = name.len() > 4 && name.as_bytes()[name.len() - 4..name.len() - 1] == *b".sw";
    name.ends_with('~')
        || name.starts_with(".#")
        || (name.starts_with('#') && name.ends_with('#'))
        || swap
        || [".tmp", ".temp", ".crswap", ".kate-swp", "___jb_tmp___", "___jb_old___"].iter().any(|s| name.ends_with(s))
        || name.starts_with(".goutputstream-")
        || matches!(name, ".DS_Store" | "4913")
}

#[derive(Debug, Default)]
pub struct Ignore {
    rules: Vec<Rule>,
}

impl Ignore {
    /// `.gitignore` lines followed by `-i` globs; last matching rule wins.
    pub fn new(gitignore: &str, custom: &[String]) -> Ignore {
        Ignore { rules: gitignore.lines().chain(custom.iter().map(String::as_str)).filter_map(Rule::parse).collect() }
    }

    pub fn matches(&self, rel: &str, name: &str, is_dir: bool) -> bool {
        let builtin = if is_dir {
            matches!(name, ".git" | ".hg" | ".svn" | ".jj" | ".forge" | "node_modules") || rel == "target"
        } else {
            temporary(name)
        };
        builtin || self.rules.iter().rev().find(|rule| rule.matches(rel, name, is_dir)).is_some_and(|rule| !rule.negated)
    }
}

type Stamp = (Option<SystemTime>, u64);

struct Root {
    path: PathBuf,
    ignore: Ignore,
}

impl Root {
    fn load_ignore(path: &Path, opts: &Options) -> Ignore {
        let gitignore = if opts.vcs_ignores { fs::read_to_string(path.join(".gitignore")).unwrap_or_default() } else { String::new() };
        Ignore::new(&gitignore, &opts.ignores)
    }
}

#[derive(Default)]
struct Scan {
    files: HashMap<PathBuf, Stamp>,
    dirs: Vec<PathBuf>,
    pruned: Vec<PathBuf>,
}

fn scan(roots: &[Root]) -> Scan {
    let mut out = Scan::default();
    for root in roots {
        let Ok(meta) = fs::metadata(&root.path) else { continue };
        if !meta.is_dir() {
            out.files.insert(root.path.clone(), (meta.modified().ok(), meta.len()));
            out.dirs.push(root.path.clone());
            continue;
        }
        let mut stack = vec![(root.path.clone(), String::new())];
        while let Some((dir, rel)) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else { continue };
            let (mut files, mut subdirs, mut pruned, mut cache) = (Vec::new(), Vec::new(), Vec::new(), false);
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if name == "CACHEDIR.TAG" && !rel.is_empty() {
                    cache = true;
                    break;
                }
                let Ok(kind) = entry.file_type() else { continue };
                // Follow file symlinks; skip directory/broken symlinks to avoid loops.
                let linked = if kind.is_symlink() {
                    match fs::metadata(entry.path()) {
                        Ok(m) if m.is_file() => Some(m),
                        _ => continue,
                    }
                } else {
                    None
                };
                let is_dir = kind.is_dir();
                let below = if rel.is_empty() { name.to_string() } else { format!("{rel}/{name}") };
                if root.ignore.matches(&below, name, is_dir) {
                    if is_dir {
                        pruned.push(entry.path());
                    }
                } else if is_dir {
                    subdirs.push((entry.path(), below));
                } else if let Some(meta) = linked.or_else(|| entry.metadata().ok()) {
                    files.push((entry.path(), (meta.modified().ok(), meta.len())));
                }
            }
            if cache {
                out.pruned.push(dir);
                continue;
            }
            out.dirs.push(dir);
            out.files.extend(files);
            out.pruned.extend(pruned);
            stack.extend(subdirs);
        }
    }
    out
}

fn diff(old: &HashMap<PathBuf, Stamp>, new: &HashMap<PathBuf, Stamp>) -> Vec<PathBuf> {
    let mut changed: Vec<PathBuf> = new.iter().filter(|(path, stamp)| old.get(*path) != Some(stamp)).map(|(path, _)| path.clone()).collect();
    changed.extend(old.keys().filter(|path| !new.contains_key(*path)).cloned());
    changed.sort();
    changed
}

#[derive(Debug)]
pub struct Debounce {
    quiet: Duration,
    pending: BTreeSet<PathBuf>,
    last: Option<Instant>,
}

impl Debounce {
    pub fn new(quiet: Duration) -> Debounce {
        Debounce { quiet, pending: BTreeSet::new(), last: None }
    }

    pub fn add(&mut self, changed: Vec<PathBuf>, now: Instant) {
        if !changed.is_empty() {
            self.pending.extend(changed);
            self.last = Some(now);
        }
    }

    pub fn remaining(&self, now: Instant) -> Option<Duration> {
        self.last.map(|last| (last + self.quiet).saturating_duration_since(now))
    }

    pub fn take_ready(&mut self, now: Instant) -> Option<Vec<PathBuf>> {
        if self.remaining(now)? > Duration::ZERO {
            return None;
        }
        self.last = None;
        Some(std::mem::take(&mut self.pending).into_iter().collect())
    }
}

#[cfg(target_os = "macos")]
mod fsevents {
    use std::ffi::{CStr, OsStr, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
    use std::time::Duration;

    #[repr(C)]
    struct Context {
        version: isize,
        info: *mut c_void,
        retain: Option<extern "C" fn(info: *const c_void) -> *const c_void>,
        release: Option<extern "C" fn(info: *const c_void)>,
        copy_description: *const c_void,
    }

    #[repr(C)]
    struct Opaque {
        _private: [u8; 0],
    }

    type Callback = extern "C" fn(stream: *const c_void, info: *mut c_void, count: usize, paths: *mut c_void, flags: *const u32, ids: *const u64);

    /// CoreServices FSEvents symbols loaded on demand (`crate::framework`).
    #[derive(Clone, Copy)]
    struct Api {
        type_array_callbacks: *const Opaque,
        string_create_with_bytes: unsafe extern "C" fn(allocator: *const c_void, bytes: *const u8, len: isize, encoding: u32, external: u8) -> *const c_void,
        array_create: unsafe extern "C" fn(allocator: *const c_void, values: *const *const c_void, count: isize, callbacks: *const Opaque) -> *const c_void,
        release: unsafe extern "C" fn(object: *const c_void),
        stream_create: unsafe extern "C" fn(allocator: *const c_void, callback: Callback, context: *const Context, paths: *const c_void, since: u64, latency: f64, flags: u32) -> *mut c_void,
        stream_set_dispatch_queue: unsafe extern "C" fn(stream: *mut c_void, queue: *mut c_void),
        stream_start: unsafe extern "C" fn(stream: *mut c_void) -> u8,
        stream_stop: unsafe extern "C" fn(stream: *mut c_void),
        stream_invalidate: unsafe extern "C" fn(stream: *mut c_void),
        stream_release: unsafe extern "C" fn(stream: *mut c_void),
    }

    impl Api {
        fn load() -> Option<Api> {
            let lib = crate::framework::Framework::open(c"/System/Library/Frameworks/CoreServices.framework/CoreServices")?;
            // SAFETY: each symbol with the type of its C declaration.
            unsafe {
                Some(Api {
                    type_array_callbacks: lib.symbol(c"kCFTypeArrayCallBacks")?,
                    string_create_with_bytes: lib.symbol(c"CFStringCreateWithBytes")?,
                    array_create: lib.symbol(c"CFArrayCreate")?,
                    release: lib.symbol(c"CFRelease")?,
                    stream_create: lib.symbol(c"FSEventStreamCreate")?,
                    stream_set_dispatch_queue: lib.symbol(c"FSEventStreamSetDispatchQueue")?,
                    stream_start: lib.symbol(c"FSEventStreamStart")?,
                    stream_stop: lib.symbol(c"FSEventStreamStop")?,
                    stream_invalidate: lib.symbol(c"FSEventStreamInvalidate")?,
                    stream_release: lib.symbol(c"FSEventStreamRelease")?,
                })
            }
        }
    }

    unsafe extern "C" {
        fn dispatch_queue_create(label: *const c_char, attributes: *const c_void) -> *mut c_void;
        fn dispatch_release(object: *mut c_void);
    }

    const UTF8: u32 = 0x0800_0100;
    const SINCE_NOW: u64 = u64::MAX;
    const FLAGS: u32 = 0x2 | 0x10; // kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagFileEvents

    struct Shared {
        woken: Mutex<bool>,
        wake: Condvar,
        pruned: RwLock<Vec<PathBuf>>,
    }

    pub struct Stream {
        api: Api,
        stream: *mut c_void,
        queue: *mut c_void,
        shared: Arc<Shared>,
    }

    extern "C" fn retain_shared(info: *const c_void) -> *const c_void {
        // SAFETY: `info` is the `Arc<Shared>` of `Stream::new`, alive: its caller holds a reference.
        unsafe { Arc::increment_strong_count(info as *const Shared) };
        info
    }

    extern "C" fn release_shared(info: *const c_void) {
        // SAFETY: gives back one reference `retain_shared` took.
        unsafe { Arc::decrement_strong_count(info as *const Shared) };
    }

    extern "C" fn on_events(_stream: *const c_void, info: *mut c_void, count: usize, paths: *mut c_void, _flags: *const u32, _ids: *const u64) {
        // SAFETY: `info` is the `Shared` the stream holds a reference to (`retain_shared`);
        // without `kFSEventStreamCreateFlagUseCFTypes`, `paths` is `count` C strings.
        let shared = unsafe { &*(info as *const Shared) };
        let paths = unsafe { std::slice::from_raw_parts(paths as *const *const c_char, count) };
        let pruned = shared.pruned.read().unwrap_or_else(PoisonError::into_inner);
        let counts = paths.iter().any(|&path| {
            let path = Path::new(OsStr::from_bytes(unsafe { CStr::from_ptr(path) }.to_bytes()));
            !pruned.iter().any(|dir| path.starts_with(dir))
        });
        if counts {
            *shared.woken.lock().unwrap_or_else(PoisonError::into_inner) = true;
            shared.wake.notify_all();
        }
    }

    impl Stream {
        pub fn new(dirs: &[PathBuf]) -> Option<Stream> {
            let api = Api::load()?;
            let shared = Arc::new(Shared { woken: Mutex::new(false), wake: Condvar::new(), pruned: RwLock::new(Vec::new()) });
            // SAFETY: plain CoreFoundation calls; every object created here is released, and the stream keeps what it needs.
            unsafe {
                let strings: Vec<*const c_void> =
                    dirs.iter().map(|d| d.as_os_str().as_bytes()).map(|b| (api.string_create_with_bytes)(std::ptr::null(), b.as_ptr(), b.len() as isize, UTF8, 0)).collect();
                if strings.iter().any(|s| s.is_null()) || strings.is_empty() {
                    strings.iter().filter(|s| !s.is_null()).for_each(|&s| (api.release)(s));
                    return None;
                }
                let array = (api.array_create)(std::ptr::null(), strings.as_ptr(), strings.len() as isize, api.type_array_callbacks);
                strings.iter().for_each(|&s| (api.release)(s));
                if array.is_null() {
                    return None;
                }
                let context = Context { version: 0, info: Arc::as_ptr(&shared) as *mut c_void, retain: Some(retain_shared), release: Some(release_shared), copy_description: std::ptr::null() };
                let stream = (api.stream_create)(std::ptr::null(), on_events, &context, array, SINCE_NOW, 0.02, FLAGS);
                (api.release)(array);
                if stream.is_null() {
                    return None;
                }
                let queue = dispatch_queue_create(c"forge.watch".as_ptr(), std::ptr::null());
                (api.stream_set_dispatch_queue)(stream, queue);
                if (api.stream_start)(stream) == 0 {
                    (api.stream_invalidate)(stream);
                    (api.stream_release)(stream);
                    dispatch_release(queue);
                    return None;
                }
                Some(Stream { api, stream, queue, shared })
            }
        }

        pub fn set_pruned(&self, pruned: &[PathBuf]) {
            let mut current = self.shared.pruned.write().unwrap_or_else(PoisonError::into_inner);
            if *current != pruned {
                *current = pruned.to_vec();
            }
        }

        pub fn wait(&self, timeout: Duration) -> bool {
            let mut woken = self.shared.woken.lock().unwrap_or_else(PoisonError::into_inner);
            if !*woken {
                woken = self.shared.wake.wait_timeout(woken, timeout).unwrap_or_else(PoisonError::into_inner).0;
            }
            std::mem::take(&mut *woken)
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            // SAFETY: the stream and its queue were created in `new`.
            unsafe {
                (self.api.stream_stop)(self.stream);
                (self.api.stream_invalidate)(self.stream);
                (self.api.stream_release)(self.stream);
                dispatch_release(self.queue);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Instant;

        #[test]
        fn core_services_symbols_all_resolve() {
            assert!(Api::load().is_some(), "CoreServices or one of its FSEvents symbols did not load");
        }

        #[test]
        fn a_stream_gives_back_what_it_holds() {
            let dir = crate::private_tmp::PrivateDir::new("watch-fsevents").unwrap();
            let Some(stream) = Stream::new(&[dir.path().canonicalize().unwrap()]) else { return };
            let shared = stream.shared.clone();
            assert_eq!(Arc::strong_count(&shared), 3);
            drop(stream);
            let deadline = Instant::now() + Duration::from_secs(20);
            while Arc::strong_count(&shared) > 1 {
                assert!(Instant::now() < deadline, "{} references are left", Arc::strong_count(&shared));
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod inotify {
    use std::collections::{HashMap, HashSet};
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::time::Duration;

    const MASK: u32 = libc::IN_MODIFY | libc::IN_CLOSE_WRITE | libc::IN_CREATE | libc::IN_DELETE | libc::IN_MOVED_FROM | libc::IN_MOVED_TO | libc::IN_DELETE_SELF | libc::IN_MOVE_SELF;

    pub struct Watches {
        fd: OwnedFd,
        watched: HashMap<PathBuf, i32>,
    }

    impl Watches {
        pub fn new() -> Option<Watches> {
            // SAFETY: a new descriptor, owned from here on.
            let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            (fd >= 0).then(|| Watches { fd: unsafe { OwnedFd::from_raw_fd(fd) }, watched: HashMap::new() })
        }

        /// Sync watches to `dirs`; returns false on `ENOSPC` (`fs.inotify.max_user_watches`).
        pub fn watch(&mut self, dirs: &[PathBuf]) -> bool {
            let mut watched = HashMap::with_capacity(dirs.len());
            for dir in dirs {
                let Ok(path) = CString::new(dir.as_os_str().as_bytes()) else { continue };
                // SAFETY: `path` is a C string that outlives the call.
                let descriptor = unsafe { libc::inotify_add_watch(self.fd.as_raw_fd(), path.as_ptr(), MASK) };
                if descriptor >= 0 {
                    watched.insert(dir.clone(), descriptor);
                } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOSPC) {
                    return false;
                }
            }
            // Renamed dirs reuse their descriptor; remove only descriptors no longer live.
            let live: HashSet<i32> = watched.values().copied().collect();
            for descriptor in self.watched.values().filter(|d| !live.contains(d)) {
                // SAFETY: a descriptor `inotify_add_watch` returned for this instance.
                unsafe { libc::inotify_rm_watch(self.fd.as_raw_fd(), *descriptor) };
            }
            self.watched = watched;
            true
        }

        #[cfg(test)]
        pub fn kernel_count(&self) -> usize {
            std::fs::read_to_string(format!("/proc/self/fdinfo/{}", self.fd.as_raw_fd())).unwrap().lines().filter(|l| l.starts_with("inotify ")).count()
        }

        pub fn wait(&self, timeout: Duration) -> bool {
            let mut poll = libc::pollfd { fd: self.fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            let millis = timeout.as_millis().min(i32::MAX as u128) as i32;
            // SAFETY: one valid `pollfd`.
            if unsafe { libc::poll(&mut poll, 1, millis) } <= 0 {
                return false;
            }
            let mut buffer = [0u8; 4096];
            // SAFETY: reads at most the buffer's length; the descriptor does not block.
            while unsafe { libc::read(self.fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) } > 0 {}
            true
        }
    }
}

#[cfg(windows)]
mod dirchanges {
    use std::cell::Cell;
    use std::ffi::{OsString, c_void};
    use std::fs;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: *mut c_void,
    }

    unsafe extern "system" {
        fn CreateEventW(attributes: *const c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
        fn ResetEvent(event: *mut c_void) -> i32;
        fn ReadDirectoryChangesW(
            directory: *mut c_void, buffer: *mut c_void, length: u32, watch_subtree: i32, filter: u32,
            returned: *mut u32, overlapped: *mut Overlapped, completion: *const c_void,
        ) -> i32;
        fn GetOverlappedResult(file: *mut c_void, overlapped: *mut Overlapped, transferred: *mut u32, wait: i32) -> i32;
        fn CancelIoEx(file: *mut c_void, overlapped: *mut Overlapped) -> i32;
        fn WaitForMultipleObjects(count: u32, handles: *const *mut c_void, wait_all: i32, millis: u32) -> u32;
    }

    const FILE_LIST_DIRECTORY: u32 = 0x0001;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILTER: u32 = 0x0001 | 0x0002 | 0x0008 | 0x0010 | 0x0040;
    const WAIT_TIMEOUT: u32 = 258;
    const MAXIMUM_WAIT_OBJECTS: usize = 64;
    const ERROR_IO_INCOMPLETE: i32 = 996;
    const BUFFER_WORDS: usize = 16 * 1024;

    /// Heap-owned `overlapped` and `buffer` stay pinned while kernel I/O is in flight.
    struct Watch {
        dir: fs::File,
        path: PathBuf,
        event: OwnedHandle,
        overlapped: *mut Overlapped,
        buffer: *mut [u32; BUFFER_WORDS],
        armed: Cell<bool>,
    }

    impl Watch {
        fn new(path: &Path) -> Option<Watch> {
            let dir = fs::File::options().access_mode(FILE_LIST_DIRECTORY).custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED).open(path).ok()?;
            // SAFETY: a new manual-reset event, owned from here on.
            let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            let event = (!event.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(event) })?;
            let overlapped = Box::into_raw(Box::new(Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: event.as_raw_handle() }));
            let buffer = Box::into_raw(Box::new([0u32; BUFFER_WORDS]));
            let watch = Watch { dir, path: path.to_path_buf(), event, overlapped, buffer, armed: Cell::new(false) };
            watch.arm().then_some(watch)
        }

        fn arm(&self) -> bool {
            // SAFETY: no read is in flight on this handle (the last one completed); the buffer and the structure outlive the next one (see `Drop`).
            let armed = unsafe {
                ResetEvent(self.event.as_raw_handle());
                ReadDirectoryChangesW(
                    self.dir.as_raw_handle(), self.buffer.cast(), (BUFFER_WORDS * 4) as u32, 1, FILTER,
                    std::ptr::null_mut(), self.overlapped, std::ptr::null(),
                ) != 0
            };
            self.armed.set(armed);
            armed
        }

        fn take(&self, pruned: &[PathBuf]) -> Option<bool> {
            if !self.armed.get() {
                return None;
            }
            let mut returned = 0u32;
            // SAFETY: the read in flight on this handle uses this structure.
            let ok = unsafe { GetOverlappedResult(self.dir.as_raw_handle(), self.overlapped, &mut returned, 0) } != 0;
            if !ok && std::io::Error::last_os_error().raw_os_error() == Some(ERROR_IO_INCOMPLETE) {
                return None;
            }
            let counts = !ok || returned == 0 || {
                // SAFETY: the read completed: the kernel wrote `returned` bytes of the buffer and no longer touches it.
                let bytes = unsafe { std::slice::from_raw_parts(self.buffer.cast::<u8>(), (returned as usize).min(BUFFER_WORDS * 4)) };
                counts(&self.path, bytes, pruned)
            };
            self.arm();
            Some(counts)
        }
    }

    impl Drop for Watch {
        fn drop(&mut self) {
            // SAFETY: once the read in flight is cancelled and has completed, nothing writes to the two allocations any more.
            unsafe {
                if self.armed.get() {
                    CancelIoEx(self.dir.as_raw_handle(), self.overlapped);
                    let mut returned = 0u32;
                    GetOverlappedResult(self.dir.as_raw_handle(), self.overlapped, &mut returned, 1);
                }
                drop(Box::from_raw(self.overlapped));
                drop(Box::from_raw(self.buffer));
            }
        }
    }

    /// True if any `FILE_NOTIFY_INFORMATION` record hits outside `pruned` (or fails to parse).
    pub(super) fn counts(base: &Path, records: &[u8], pruned: &[PathBuf]) -> bool {
        let u32_at = |at: usize| records.get(at..at + 4).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize);
        let mut at = 0;
        loop {
            let (Some(next), Some(len)) = (u32_at(at), u32_at(at + 8)) else { return true };
            let Some(name) = records.get(at + 12..at + 12 + len) else { return true };
            let name: Vec<u16> = name.as_chunks::<2>().0.iter().map(|&c| u16::from_ne_bytes(c)).collect();
            let path = base.join(OsString::from_wide(&name));
            if !pruned.iter().any(|dir| path.starts_with(dir)) {
                return true;
            }
            if next == 0 {
                return false;
            }
            at += next;
        }
    }

    pub struct Watches {
        watches: Vec<Watch>,
        pruned: Vec<PathBuf>,
    }

    impl Watches {
        pub fn new(dirs: &[PathBuf]) -> Option<Watches> {
            if dirs.is_empty() || dirs.len() > MAXIMUM_WAIT_OBJECTS {
                return None;
            }
            Some(Watches { watches: dirs.iter().map(|d| Watch::new(d)).collect::<Option<Vec<_>>>()?, pruned: Vec::new() })
        }

        pub fn set_pruned(&mut self, pruned: &[PathBuf]) {
            if self.pruned != pruned {
                self.pruned = pruned.to_vec();
            }
        }

        pub fn wait(&self, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            loop {
                let events: Vec<*mut c_void> = self.watches.iter().filter(|w| w.armed.get()).map(|w| w.event.as_raw_handle()).collect();
                let left = deadline.saturating_duration_since(Instant::now());
                if events.is_empty() {
                    std::thread::sleep(left);
                    return false;
                }
                let millis = left.as_micros().div_ceil(1000).min(u128::from(u32::MAX - 1)) as u32;
                // SAFETY: `events` holds open event handles.
                let woken = unsafe { WaitForMultipleObjects(events.len() as u32, events.as_ptr(), 0, millis) };
                if woken == WAIT_TIMEOUT || woken as usize >= events.len() {
                    return false;
                }
                // Drain every completed read (non-short-circuiting `|`).
                if self.watches.iter().fold(false, |acc, w| acc | w.take(&self.pruned).unwrap_or(false)) {
                    return true;
                }
                if Instant::now() >= deadline {
                    return false;
                }
            }
        }
    }
}

enum Notifier {
    Poll,
    #[cfg(target_os = "macos")]
    FsEvents(fsevents::Stream),
    #[cfg(target_os = "linux")]
    Inotify(inotify::Watches),
    #[cfg(windows)]
    DirChanges(dirchanges::Watches),
}

impl Notifier {
    fn new(roots: &[Root], poll: bool) -> Notifier {
        if poll {
            return Notifier::Poll;
        }
        #[cfg(any(target_os = "macos", windows))]
        let dirs: Vec<PathBuf> = roots.iter().map(|r| if r.path.is_dir() { r.path.clone() } else { r.path.parent().unwrap_or(&r.path).to_path_buf() }).collect();
        #[cfg(target_os = "macos")]
        if let Some(stream) = fsevents::Stream::new(&dirs) {
            return Notifier::FsEvents(stream);
        }
        #[cfg(windows)]
        if let Some(watches) = dirchanges::Watches::new(&dirs) {
            return Notifier::DirChanges(watches);
        }
        #[cfg(target_os = "linux")]
        if let Some(watches) = inotify::Watches::new() {
            return Notifier::Inotify(watches);
        }
        let _ = roots;
        Notifier::Poll
    }

    fn name(&self) -> &'static str {
        match self {
            Notifier::Poll => "polling",
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(_) => "fsevents",
            #[cfg(target_os = "linux")]
            Notifier::Inotify(_) => "inotify",
            #[cfg(windows)]
            Notifier::DirChanges(_) => "ReadDirectoryChangesW",
        }
    }

    fn update(&mut self, scan: &Scan) {
        match self {
            Notifier::Poll => {}
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(stream) => stream.set_pruned(&scan.pruned),
            #[cfg(target_os = "linux")]
            Notifier::Inotify(watches) => {
                if !watches.watch(&scan.dirs) {
                    status("too many directories for inotify (fs.inotify.max_user_watches): polling instead");
                    *self = Notifier::Poll;
                }
            }
            #[cfg(windows)]
            Notifier::DirChanges(watches) => watches.set_pruned(&scan.pruned),
        }
        let _ = scan;
    }

    fn wait(&self, timeout: Duration) -> bool {
        match self {
            Notifier::Poll => {
                std::thread::sleep(timeout);
                false
            }
            #[cfg(target_os = "macos")]
            Notifier::FsEvents(stream) => stream.wait(timeout),
            #[cfg(target_os = "linux")]
            Notifier::Inotify(watches) => watches.wait(timeout),
            #[cfg(windows)]
            Notifier::DirChanges(watches) => watches.wait(timeout),
        }
    }
}

struct Watcher {
    roots: Vec<Root>,
    notifier: Notifier,
    files: HashMap<PathBuf, Stamp>,
    last_scan: Instant,
    cost: Duration,
}

impl Watcher {
    fn new(opts: &Options, default_root: &Path) -> Result<Watcher, String> {
        let default = [default_root.to_path_buf()];
        let paths = if opts.roots.is_empty() { &default[..] } else { &opts.roots };
        let roots = paths
            .iter()
            .map(|p| {
                let path = p.canonicalize().map_err(|e| format!("cannot watch {}: {e}", p.display()))?;
                Ok(Root { ignore: Root::load_ignore(&path, opts), path })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Start notifier before the initial scan so edits during it are not missed.
        let notifier = Notifier::new(&roots, opts.poll);
        let mut watcher = Watcher { roots, notifier, files: HashMap::new(), last_scan: Instant::now(), cost: Duration::ZERO };
        watcher.rescan(opts);
        Ok(watcher)
    }

    fn rescan(&mut self, opts: &Options) -> Vec<PathBuf> {
        let start = Instant::now();
        let mut new = scan(&self.roots);
        let changed = diff(&self.files, &new.files);
        for root in &mut self.roots {
            if changed.contains(&root.path.join(".gitignore")) {
                root.ignore = Root::load_ignore(&root.path, opts);
            }
        }
        self.files = std::mem::take(&mut new.files);
        self.notifier.update(&new);
        self.last_scan = Instant::now();
        self.cost = self.last_scan - start;
        changed
    }

    fn min_gap(&self) -> Duration {
        (self.cost * 10).max(Duration::from_millis(5))
    }

    fn idle_interval(&self) -> Duration {
        match self.notifier {
            Notifier::Poll => (self.cost * 20).clamp(Duration::from_millis(100), Duration::from_secs(5)),
            #[cfg(any(target_os = "macos", target_os = "linux", windows))]
            _ => (self.cost * 50).clamp(Duration::from_secs(2), Duration::from_secs(30)),
        }
    }
}

struct Run<'a> {
    steps: &'a [Step],
    forge: &'a Path,
    index: usize,
    child: Option<child::Group>,
    code: Option<i32>,
    started: Instant,
}

impl<'a> Run<'a> {
    fn start(steps: &'a [Step], forge: &'a Path) -> Run<'a> {
        child::set_busy(true);
        Run { steps, forge, index: 0, child: None, code: None, started: Instant::now() }
    }

    fn poll(&mut self) -> Option<i32> {
        while self.code.is_none() {
            if let Some(group) = &mut self.child {
                if !group.leader_exited() {
                    return None;
                }
                let status = group.finish_step(STOP_GRACE);
                self.child = None;
                match status {
                    Ok(status) if status.success() => self.index += 1,
                    Ok(status) => self.code = Some(exit_code(status)),
                    Err(_) => self.code = Some(1),
                }
                continue;
            }
            let Some(step) = self.steps.get(self.index) else {
                self.code = Some(0);
                break;
            };
            if self.steps.len() > 1 {
                status(&format!("[{}/{}] {}", self.index + 1, self.steps.len(), step.label()));
            }
            match child::Group::spawn(&mut step.command(self.forge)) {
                Ok(group) => self.child = Some(group),
                Err(e) => {
                    status(&format!("cannot run `{}`: {e}", step.label()));
                    self.code = Some(127);
                }
            }
        }
        self.code
    }

    fn tick(&self) -> Duration {
        Duration::from_millis(if self.started.elapsed() < Duration::from_secs(2) { 4 } else { 40 })
    }

    fn label(&self) -> String {
        self.steps.get(self.index.min(self.steps.len() - 1)).map_or_else(String::new, Step::label)
    }

    fn stop(mut self) {
        if let Some(group) = &mut self.child {
            let _ = group.stop(STOP_GRACE);
        }
        child::set_busy(false);
    }
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        return 128 + signal;
    }
    1
}

fn paint(text: &str, color: &str) -> String {
    if std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none() {
        format!("\x1b[{color}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

fn status(text: &str) {
    eprintln!("{} {text}", paint("forge watch:", "1;36"));
}

fn describe(changed: &[PathBuf], base: &Path) -> String {
    const SHOWN: usize = 3;
    let mut text = changed.iter().take(SHOWN).map(|p| p.strip_prefix(base).unwrap_or(p).display().to_string()).collect::<Vec<_>>().join(", ");
    if changed.len() > SHOWN {
        text += &format!(" (+{} more)", changed.len() - SHOWN);
    }
    text
}

fn watch(opts: &Options, forge: &Path, cwd: &Path, default_root: &Path) -> Result<i32, String> {
    let mut watcher = Watcher::new(opts, default_root)?;
    let commands = opts.steps.iter().map(|s| format!("`{}`", s.label())).collect::<Vec<_>>().join(", ");
    let places = watcher.roots.iter().map(|r| if r.path == cwd { ".".to_string() } else { r.path.strip_prefix(cwd).unwrap_or(&r.path).display().to_string() }).collect::<Vec<_>>().join(", ");
    status(&format!("watching {places} ({} files, {}) to run {commands}", watcher.files.len(), watcher.notifier.name()));
    let mut debounce = Debounce::new(opts.debounce);
    let mut run = (!opts.postpone).then(|| Run::start(&opts.steps, forge));
    if run.is_none() {
        status("waiting for a change");
    }
    let mut next_scan = Instant::now() + watcher.idle_interval();
    let mut restarting = false;
    loop {
        if child::interrupted() {
            if let Some(run) = run.take() {
                run.stop();
            }
            return Ok(child::interrupted_code());
        }
        if let Some(current) = &mut run
            && let Some(code) = current.poll()
        {
            let (label, took) = (current.label(), format!("{:.2}s", current.started.elapsed().as_secs_f64()));
            run = None;
            child::set_busy(false);
            match code {
                0 => status(&format!("{} in {took}: {commands}", paint("ok", "1;32"))),
                _ => status(&format!("{} in {took}: `{label}` exited with {code}", paint("failed", "1;31"))),
            }
            if opts.once {
                return Ok(code);
            }
            status("waiting for a change");
        }
        let now = Instant::now();
        let until = run.as_ref().map_or(next_scan, |run| next_scan.min(now + run.tick()));
        if watcher.notifier.wait(until.saturating_duration_since(now)) {
            next_scan = next_scan.min(watcher.last_scan + watcher.min_gap());
        }
        if Instant::now() >= next_scan {
            let changed = watcher.rescan(opts);
            let now = Instant::now();
            debounce.add(changed, now);
            next_scan = now + debounce.remaining(now).unwrap_or_else(|| watcher.idle_interval());
        }
        if let Some(changed) = debounce.take_ready(Instant::now()) {
            if let Some(run) = run.take() {
                run.stop();
                restarting = true;
                // Files written during teardown belong to this restart.
                let late = watcher.rescan(opts);
                if !late.is_empty() {
                    let now = Instant::now();
                    debounce.add(changed, now);
                    debounce.add(late, now);
                    next_scan = now + debounce.remaining(now).unwrap_or_else(|| watcher.idle_interval());
                    continue;
                }
            }
            let restarted = std::mem::take(&mut restarting);
            if opts.clear {
                eprint!("\x1b[2J\x1b[3J\x1b[H");
            }
            status(&format!("{} {}{}", paint("changed", "1;33"), describe(&changed, cwd), if restarted { ": restarting" } else { "" }));
            run = Some(Run::start(&opts.steps, forge));
        }
    }
}

fn apply_toolchain(opts: &mut Options, toolchain: Option<&str>) {
    let Some(tc) = toolchain else { return };
    let arg = format!("+{tc}");
    for step in &mut opts.steps {
        if let Step::Forge(words) = step
            && !words.first().is_some_and(|w| w.len() > 1 && w.starts_with('+'))
        {
            words.insert(0, arg.clone());
        }
    }
}

/// `forge [+TOOLCHAIN] watch <args>`. Returns the exit code.
pub fn cmd_with_toolchain(toolchain: Option<&str>, args: &[String]) -> i32 {
    let mut opts = match parse(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("forge watch: {e}");
            return 2;
        }
    };
    if opts.help {
        println!("{HELP}");
        return 0;
    }
    apply_toolchain(&mut opts, toolchain);
    let run = || -> Result<i32, String> {
        let forge = std::env::current_exe().map_err(|e| e.to_string())?;
        let cwd = std::env::current_dir().and_then(|d| d.canonicalize()).map_err(|e| e.to_string())?;
        let root = crate::front::workspace_root(&cwd).unwrap_or_else(|| cwd.clone());
        child::catch_interrupts();
        watch(&opts, &forge, &cwd, &root)
    };
    run().unwrap_or_else(|e| {
        eprintln!("forge watch: {e}");
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    fn args(list: &[&str]) -> Vec<String> { list.iter().map(|s| s.to_string()).collect() }
    fn forge(list: &[&str]) -> Step { Step::Forge(args(list)) }
    fn options(list: &[&str]) -> Options { parse(&args(list)).unwrap() }
    fn write(dir: &Path, file: &str, text: &str) {
        let p = dir.join(file);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }
    fn roots(dir: &Path, opts: &Options) -> Vec<Root> {
        let path = dir.canonicalize().unwrap();
        vec![Root { ignore: Root::load_ignore(&path, opts), path }]
    }
    fn names(dir: &Path, paths: &[PathBuf]) -> Vec<String> {
        let dir = dir.canonicalize().unwrap();
        paths.iter().map(|p| p.strip_prefix(&dir).unwrap().to_str().unwrap().replace('\\', "/")).collect()
    }
    fn next_change(watcher: &mut Watcher, opts: &Options) -> Vec<PathBuf> {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            watcher.notifier.wait(Duration::from_millis(20));
            let changed = watcher.rescan(opts);
            if !changed.is_empty() { return changed; }
            assert!(Instant::now() < deadline, "no change was seen");
        }
    }

    #[test]
    fn words_and_options_parsing() {
        assert_eq!(split_words("run -- --port 1").unwrap(), ["run", "--", "--port", "1"]);
        assert_eq!(split_words("  test  'a b'  \"c \\\"d\\\"\" e\\ f ''").unwrap(), ["test", "a b", "c \"d\"", "e f", ""]);
        assert!(split_words("").unwrap().is_empty());
        for bad in ["test 'open", "test \"open", "test\\"] { assert!(split_words(bad).is_err(), "{bad}"); }

        let o = options(&[]);
        assert_eq!((o.steps, o.debounce, o.clear, o.postpone, o.once, o.vcs_ignores), (vec![forge(&["check"])], Duration::from_millis(150), false, false, false, true));
        let o = options(&["-x", "check", "-s", "echo done", "--exec=test -p app", "-xclippy", "-x", "cargo doc", "--", "run", "--", "a b"]);
        assert_eq!(o.steps, [forge(&["check"]), Step::Shell("echo done".into()), forge(&["test", "-p", "app"]), forge(&["clippy"]), forge(&["doc"]), forge(&["run", "--", "a b"])]);
        let o = options(&["-w", "src", "--watch=Cargo.toml", "-i", "*.snap", "--ignore", "docs", "--debounce-ms", "20", "-c", "--postpone", "--once", "--poll", "--no-vcs-ignores"]);
        assert_eq!((o.roots, o.ignores, o.debounce, o.clear, o.postpone, o.once, o.poll, o.vcs_ignores), (vec![PathBuf::from("src"), PathBuf::from("Cargo.toml")], args(&["*.snap", "docs"]), Duration::from_millis(20), true, true, true, true, false));
        assert!(options(&["--help"]).help);
        for bad in [&["-x"][..], &["--debounce-ms", "soon"], &["--frobnicate"], &["check"], &["-x", ""], &["--once=1"], &["-x", "--once"], &["-s", "--once"], &["-w", "--once"], &["-i", "--once"], &["--debounce-ms", "--once"], &["-i", "-x"], &["-s", "--"]] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
        let o = options(&["--exec=--once", "--shell=--once", "--watch=--once", "--ignore=--once", "-w--once", "-i--once"]);
        assert_eq!((o.steps, o.roots, o.ignores), (vec![forge(&["--once"]), Step::Shell("--once".into())], vec![PathBuf::from("--once"); 2], args(&["--once", "--once"])));
        let o = options(&["-x", "--version", "-i", "-generated", "--once"]);
        assert_eq!((o.steps, o.ignores, o.once), (vec![forge(&["--version"])], args(&["-generated"]), true));
        let mut o = options(&["-x", "test", "-x", "+stable clippy", "-s", "echo ok"]);
        apply_toolchain(&mut o, Some("nightly-2026-11-13"));
        assert_eq!(o.steps, [forge(&["+nightly-2026-11-13", "test"]), forge(&["+stable", "clippy"]), Step::Shell("echo ok".into())]);
        let mut def = options(&[]);
        apply_toolchain(&mut def, Some("nightly-2026-11-13"));
        assert_eq!(def.steps, [forge(&["+nightly-2026-11-13", "check"])]);
    }

    #[test]
    fn globs_star_runs_and_memoization() {
        for (p, t, want) in [
            ("*.rs", "main.rs", true), ("*", "a", true), ("a?c", "abc", true), ("src/*.rs", "src/a.rs", true), ("src/**", "src/a/b.rs", true), ("**/gen", "gen", true),
            ("**/gen", "a/b/gen", true), ("a/**/z", "a/z", true), ("a/**/z", "a/b/c/z", true), ("[a-c]x", "bx", true), ("[!a-c]x", "dx", true), ("*.sw[a-p]", "x.swp", true),
            ("a\\*", "a*", true), ("", "", true), ("****/.rs", "x/.rs", true), ("src/**.rs", "src/a.rs", true), ("a/**/b", "a/b", true), ("a/**", "a/x/y", true),
            ("**/b.rs", "a/b.rs", true), ("***/x", "a/b/x", true), ("a/***/x", "a/b/c/x", true), ("x/***.rs", "x/a.rs", true), ("*.rs", "src/main.rs", false), ("a?c", "a/c", false),
            ("src/*.rs", "src/a/b.rs", false), ("**/gen", "regen", false), ("[a-c]x", "dx", false), ("[!a-c]x", "bx", false), ("a\\*", "ab", false), ("a", "ab", false),
            ("ab", "a", false), ("****/.rs", "a.rs", false), ("src/**.rs", "src/a/b.rs", false), ("a**b/c", "a/x/b/c", false), ("a/**b", "a/x/yb", false), ("x/***.rs", "x/a/b.rs", false),
        ] { assert_eq!(glob(p.as_bytes(), t.as_bytes()), want, "{p} vs {t}"); }
        let (start, name) = (Instant::now(), "a".repeat(64));
        assert!(!glob(b"*a*a*a*a*a*a*a*a*b", name.as_bytes()) && !glob(b"*[a]*[a]*[a]*[a]*[a]*[a]*[a]*[a]*b", name.as_bytes()));
        assert!(!glob(b"**a**a**a**a**a**a**b", format!("{name}/{name}/{name}").as_bytes()) && glob(b"*a*a*a*a*a*a*a*a*", name.as_bytes()));
        assert!(start.elapsed() < Duration::from_secs(1), "{:?}", start.elapsed());

        fn glob_ref(p: &[u8], t: &[u8]) -> bool {
            match p {
                [] => t.is_empty(),
                [b'*', b'*', b'/', r @ ..] => glob_ref(r, t) || t.iter().enumerate().any(|(i, &c)| c == b'/' && glob_ref(r, &t[i + 1..])),
                [b'*', b'*', r @ ..] => (0..=t.len()).any(|i| glob_ref(r, &t[i..])),
                [b'*', r @ ..] => (0..=t.len()).take_while(|&i| i == 0 || t[i - 1] != b'/').any(|i| glob_ref(r, &t[i..])),
                [b'?', r @ ..] => t.first().is_some_and(|&c| c != b'/') && glob_ref(r, &t[1..]),
                [b'[', b'a', b'b', b']', r @ ..] => t.first().is_some_and(|&c| c == b'a' || c == b'b') && glob_ref(r, &t[1..]),
                [b'[', b'!', b'a', b']', r @ ..] => t.first().is_some_and(|&c| c != b'a' && c != b'/') && glob_ref(r, &t[1..]),
                [c, r @ ..] => t.first() == Some(c) && glob_ref(r, &t[1..]),
            }
        }
        let collapse = |p: &[u8]| p.split(|&b| b == b'/').map(|c| if !c.is_empty() && c.iter().all(|&b| b == b'*') { vec![b'*'; c.len().min(2)] } else { let mut v = Vec::new(); for &b in c { if b != b'*' || v.last() != Some(&b'*') { v.push(b); } } v }).collect::<Vec<_>>().join(&b'/');
        let mut seed = 0x2545f4914f6cdd1du64;
        let parts: [&[u8]; 9] = [b"a", b"b", b"/", b"*", b"**", b"**/", b"?", b"[ab]", b"[!a]"];
        let mut next = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
        for _ in 0..10_000 {
            let pattern = collapse(&(0..next(7)).flat_map(|_| parts[next(parts.len())].iter().copied()).collect::<Vec<_>>());
            let text: Vec<u8> = (0..next(9)).map(|_| b"ab/"[next(3)]).collect();
            assert_eq!(glob(&pattern, &text), glob_ref(&pattern, &text));
        }
    }

    #[test]
    fn ignore_rules_spaces_classes_and_builtins() {
        let ig = Ignore::new("# comment\n*.log\n!keep.log\n/dist/\ndocs/gen\nbuild/\n", &args(&["*.snap", "fixtures"]));
        for (rel, is_dir, want) in [
            ("a.log", false, true), ("deep/a.log", false, true), ("keep.log", false, false), ("deep/keep.log", false, false), ("dist", true, true), ("sub/dist", true, false),
            ("dist", false, false), ("docs/gen", true, true), ("other/docs/gen", true, false), ("a/build", true, true), ("a/build", false, false), ("tests/x.snap", false, true),
            ("tests/fixtures", true, true), ("fixtures", false, true), ("src/main.rs", false, false), ("src", true, false), (".cargo/config.toml", false, false),
        ] { assert_eq!(ig.matches(rel, rel.rsplit('/').next().unwrap(), is_dir), want, "{rel} dir={is_dir}"); }
        for (line, want) in [
            ("name  ", Some("name")), ("  name", Some("  name")), ("name\\ ", Some("name\\ ")), ("name\\   ", Some("name\\ ")), ("name\\\\ ", Some("name\\\\")),
            ("a b", Some("a b")), ("name\t", Some("name\t")), ("name\r", Some("name")), ("", None), ("   ", None), ("# comment", None), ("!", None), ("/", None), (" # not a comment", Some(" # not a comment")),
        ] { assert_eq!(Rule::parse(line).map(|r| r.glob).as_deref(), want, "{line:?}"); }
        let ig = Ignore::new(" leading.txt\ntrailing\\ \nplain   \n\\#hash\n\\!bang\n", &args(&[" custom "]));
        for (n, want) in [(" leading.txt", true), ("leading.txt", false), ("trailing ", true), ("trailing", false), ("plain", true), ("plain   ", false), ("#hash", true), ("!bang", true), (" custom", true), ("custom", false)] {
            assert_eq!(ig.matches(n, n, false), want, "{n:?}");
        }
        for (p, n, want) in [
            ("[a-c]", "b", true), ("[a-c]", "d", false), ("[a\\-c]", "-", true), ("[a\\-c]", "b", false), ("[\\]]", "]", true), ("[\\]]", "\\", false), ("[\\]a]", "a", true),
            ("[\\\\]", "\\", true), ("[\\a-c]", "b", true), ("[\\a-c]", "\\", false), ("[a-\\c]", "c", true), ("[[:alpha:]]", "Z", true), ("[[:alpha:]]", "1", false), ("[![:alpha:]]", "1", true),
            ("[![:alpha:]]", "a", false), ("[[:alpha:][:digit:]]", "5", true), ("[[:alpha:]0-9]", "7", true), ("[[:space:]]", "\t", true), ("[[:space:]]", "\x0b", false), ("[[:punct:]]", "!", true),
            ("[[:punct:]]", "a", false), ("[[:xdigit:]]", "f", true), ("[[:xdigit:]]", "g", false), ("[[:upper:]]", "A", true), ("[[:upper:]]", "a", false), ("[]]", "]", true), ("[]]", "a", false),
            ("[!]]", "a", true), ("[!]]", "]", false), ("[a/]", "a", true), ("[a\\]", "a", false), ("[a", "a", false), ("[[:alpha:]", "a", false), ("[[:foo:]]", "a", false), ("[[:]]", ":", false),
        ] { assert_eq!(Rule::parse(p).is_some_and(|r| r.matches(n, n, false)), want, "{p} vs {n:?}"); }
        let ig = Ignore::new("[[:alpha:]].txt\n[\\]].log\n!target\n!.git\n", &[]);
        assert!(ig.matches("a.txt", "a.txt", false) && ig.matches("].log", "].log", false) && !ig.matches("1.txt", "1.txt", false));
        for d in [".git", "a/.git", ".hg", ".svn", ".jj", ".forge", "web/node_modules", "target"] { assert!(ig.matches(d, d.rsplit('/').next().unwrap(), true), "{d}"); }
        assert!(!ig.matches("src/target", "target", true));
        for f in ["main.rs~", ".#main.rs", "#main.rs#", ".main.rs.swp", "main.rs.swx", "x.tmp", ".DS_Store", "4913", "main.rs___jb_tmp___", ".goutputstream-AB12"] { assert!(temporary(f) && ig.matches(f, f, false), "{f}"); }
        for f in ["main.rs", ".gitignore", ".env", "sw", "a.swift", "tmp", "notes.txt"] { assert!(!temporary(f), "{f}"); }
    }

    #[test]
    fn scans_single_file_and_diff() {
        let dir = PrivateDir::new("watch-scan").unwrap();
        let (d, d2) = (dir.path().join("s"), dir.path().join("d"));
        for f in ["Cargo.toml", "src/main.rs", "src/target/mod.rs", "src/deep/er/x.rs", ".cargo/config.toml", "target/debug/app", ".git/HEAD", ".forge/x", "out/CACHEDIR.TAG", "out/debug/app.d", "src/main.rs~", "src/.main.rs.swp", "gen/a.rs", "notes.snap", "web/node_modules/p/index.js"] { write(&d, f, "x"); }
        write(&d, ".gitignore", "/gen\n");
        let (found, canon) = (scan(&roots(&d, &options(&["-i", "*.snap"]))), d.canonicalize().unwrap());
        let (mut files, mut pruned) = (names(&d, &found.files.keys().cloned().collect::<Vec<_>>()), names(&d, &found.pruned));
        files.sort();
        pruned.sort();
        assert_eq!(files, [".cargo/config.toml", ".gitignore", "Cargo.toml", "src/deep/er/x.rs", "src/main.rs", "src/target/mod.rs"]);
        assert_eq!(pruned, [".forge", ".git", "gen", "out", "target", "web/node_modules"]);
        assert!(found.dirs.contains(&canon.join("src/deep/er")) && scan(&roots(&d, &options(&["--no-vcs-ignores"]))).files.contains_key(&canon.join("gen/a.rs")));

        let file = canon.join("Cargo.toml");
        let single = [Root { path: file.clone(), ignore: Ignore::default() }];
        let before = scan(&single);
        assert_eq!(before.files.keys().collect::<Vec<_>>(), [&file]);
        for f in ["Cargo.toml", "other.txt"] { write(&d, f, "longer"); }
        assert_eq!(diff(&before.files, &scan(&single).files), [file]);

        for f in ["a.rs", "b.rs", "sub/c.rs", "sub/d.rs"] { write(&d2, f, "one"); }
        let r = roots(&d2, &options(&[]));
        let before = scan(&r).files;
        assert!(diff(&before, &scan(&r).files).is_empty());
        write(&d2, "a.rs", "longer");
        fs::File::options().write(true).open(d2.join("b.rs")).unwrap().set_modified(SystemTime::now() + Duration::from_secs(5)).unwrap();
        write(&d2, "sub/new.rs", "one");
        fs::remove_file(d2.join("sub/d.rs")).unwrap();
        for f in ["target/debug/x", "sub/c.rs~"] { write(&d2, f, "one"); }
        let after = scan(&r).files;
        assert_eq!(names(&d2, &diff(&before, &after)), ["a.rs", "b.rs", "sub/d.rs", "sub/new.rs"]);
        assert!(diff(&after, &scan(&r).files).is_empty());
    }

    #[test]
    fn debounce_describe_and_live_watcher() {
        let (t0, ms) = (Instant::now(), Duration::from_millis);
        let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();
        let mut d = Debounce::new(ms(100));
        d.add(Vec::new(), t0);
        assert_eq!((d.remaining(t0), d.take_ready(t0)), (None, None));
        d.add(paths(&["b", "a"]), t0);
        assert_eq!((d.remaining(t0 + ms(30)), d.take_ready(t0 + ms(99))), (Some(ms(70)), None));
        d.add(paths(&["a", "c"]), t0 + ms(60));
        assert_eq!((d.take_ready(t0 + ms(120)), d.remaining(t0 + ms(120))), (None, Some(ms(40))));
        assert_eq!(d.take_ready(t0 + ms(160)), Some(paths(&["a", "b", "c"])));
        assert_eq!((d.remaining(t0 + ms(160)), d.take_ready(t0 + ms(500))), (None, None));
        let mut zero = Debounce::new(Duration::ZERO);
        zero.add(paths(&["a"]), t0);
        assert_eq!(zero.take_ready(t0), Some(paths(&["a"])));

        let base = Path::new("/work/app");
        let ps = paths(&["/work/app/src/a.rs", "/work/app/b.rs", "/elsewhere/c.rs", "/work/app/d.rs", "/work/app/e.rs"]);
        assert_eq!(describe(&ps[..2], base).replace('\\', "/"), "src/a.rs, b.rs");
        assert_eq!(describe(&ps, base).replace('\\', "/"), "src/a.rs, b.rs, /elsewhere/c.rs (+2 more)");

        let dir = PrivateDir::new("watch-live").unwrap();
        let (d, opts) = (dir.path(), options(&["--poll"]));
        for f in ["src/lib.rs", "gen/out.rs"] { write(d, f, "one"); }
        let mut w = Watcher::new(&opts, d).unwrap();
        assert_eq!((w.notifier.name(), w.files.len()), ("polling", 2));
        write(d, "src/lib.rs", "three");
        assert_eq!(names(d, &next_change(&mut w, &opts)), ["src/lib.rs"]);
        write(d, ".gitignore", "gen\n");
        assert_eq!(names(d, &next_change(&mut w, &opts)), [".gitignore"]);
        assert_eq!(names(d, &next_change(&mut w, &opts)), ["gen/out.rs"]);
        write(d, "gen/out.rs", "longer");
        write(d, "src/new.rs", "one");
        assert_eq!(names(d, &next_change(&mut w, &opts)), ["src/new.rs"]);
        assert!(Watcher::new(&options(&["-w", "/no/such/place"]), d).is_err());
    }

    #[cfg(any(target_os = "macos", target_os = "linux", windows))]
    #[test]
    fn the_system_reports_changes() {
        let dir = PrivateDir::new("watch-native").unwrap();
        let (d, opts) = (dir.path(), options(&[]));
        for (f, c) in [("src/lib.rs", "one"), ("target/CACHEDIR.TAG", "")] { write(d, f, c); }
        let mut watcher = Watcher::new(&opts, d).unwrap();
        if watcher.notifier.name() == "polling" { return; }
        while watcher.notifier.wait(Duration::from_millis(300)) {}
        let deadline = Instant::now() + Duration::from_secs(300);
        for file in ["src/lib.rs", "src/new/deep/mod.rs", "src/new/deep/mod.rs"] {
            let woken = loop {
                write(d, file, "more text");
                if watcher.notifier.wait(Duration::from_millis(200)) { break true; }
                if Instant::now() >= deadline { break false; }
            };
            let changed = if woken { next_change(&mut watcher, &opts) } else { Vec::new() };
            while watcher.notifier.wait(Duration::from_millis(300)) {}
            assert_eq!((woken, names(d, &changed)), (true, vec![file.to_string()]));
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_notifier_and_change_records() {
        let dir = PrivateDir::new("watch-windows").unwrap();
        let d = dir.path();
        for (f, c) in [("src/lib.rs", "one"), ("target/CACHEDIR.TAG", ""), ("gen/out.rs", "one"), (".gitignore", "/gen\n")] { write(d, f, c); }
        let watcher = Watcher::new(&options(&[]), d).unwrap();
        assert_eq!(watcher.notifier.name(), "ReadDirectoryChangesW");
        while watcher.notifier.wait(Duration::from_millis(300)) {}
        for f in ["target/debug/libx.rlib", "target/debug/deps/x.d", "gen/out.rs", "gen/new/deep.rs"] { write(d, f, "build output"); }
        assert!(!watcher.notifier.wait(Duration::from_millis(500)), "pruned trees woke the loop");
        write(d, "src/lib.rs", "two");
        assert!(watcher.notifier.wait(Duration::from_secs(20)));
        drop(watcher);
        write(d, "src/lib.rs", "three");
        let rec = |name: &str, last: bool| {
            let u: Vec<u8> = name.encode_utf16().flat_map(u16::to_ne_bytes).collect();
            let sz = (12 + u.len()).next_multiple_of(4);
            let mut r = vec![0u8; sz];
            r[0..4].copy_from_slice(&(if last { 0 } else { sz as u32 }).to_ne_bytes());
            r[4..8].copy_from_slice(&3u32.to_ne_bytes());
            r[8..12].copy_from_slice(&(u.len() as u32).to_ne_bytes());
            r[12..12 + u.len()].copy_from_slice(&u);
            r
        };
        let base = Path::new(r"C:\work\project");
        let pruned = [base.join("target"), base.join("gen")];
        let built = [rec(r"target\debug\libx.rlib", false), rec(r"gen\out.rs", true)].concat();
        let edited = [rec(r"target\debug\libx.rlib", false), rec(r"src\lib.rs", true)].concat();
        assert!(!dirchanges::counts(base, &built, &pruned) && dirchanges::counts(base, &edited, &pruned));
        assert!(dirchanges::counts(base, &rec(r"targets\x", true), &pruned) && dirchanges::counts(base, &built[..built.len() - 3], &pruned) && dirchanges::counts(base, &[], &pruned));
    }

    #[cfg(unix)]
    fn run_chain(steps: &[Step]) -> i32 {
        let (forge, deadline) = (PathBuf::from("/no/forge/here"), Instant::now() + Duration::from_secs(30));
        let mut run = Run::start(steps, &forge);
        loop {
            if let Some(code) = run.poll() { run.stop(); return code; }
            assert!(Instant::now() < deadline, "the chain never ended");
            std::thread::sleep(run.tick());
        }
    }

    #[cfg(unix)]
    #[test]
    fn commands_order_signals_and_process_cleanup() {
        let dir = PrivateDir::new("watch-chain").unwrap();
        let log = dir.path().join("log");
        let say = |w: &str, code: i32| Step::Shell(format!("echo {w} >> '{}'; exit {code}", log.display()));
        assert_eq!(run_chain(&[say("one", 0), say("two", 0), say("three", 0)]), 0);
        assert_eq!(fs::read_to_string(&log).unwrap(), "one\ntwo\nthree\n");
        fs::remove_file(&log).unwrap();
        assert_eq!(run_chain(&[say("one", 0), say("two", 3), say("three", 0)]), 3);
        assert_eq!(run_chain(&[Step::Forge(args(&["check"])), say("never", 0)]), 127);
        assert_eq!(fs::read_to_string(&log).unwrap(), "one\ntwo\n");
        assert_eq!(run_chain(&[Step::Shell("kill -TERM $$".into())]), 128 + libc::SIGTERM);
        assert_eq!(run_chain(&[Step::Shell("kill -SEGV $$".into())]), 128 + libc::SIGSEGV);
        assert_eq!(run_chain(&[Step::Shell("exit 3".into())]), 3);

        // Finished step kills background children before next step (single stat/ps read avoids zombie race).
        let (pid_file, seen) = (dir.path().join("pid"), dir.path().join("seen"));
        #[cfg(target_os = "linux")]
        let probe = format!("pid=$(cat '{}'); stat=$(cat \"/proc/$pid/stat\" 2>/dev/null); rest=${{stat##*) }}; state=${{rest%% *}}; case \"$stat:$state\" in :*|*:Z|*:X) echo gone ;; *) echo running ;; esac > '{}'", pid_file.display(), seen.display());
        #[cfg(not(target_os = "linux"))]
        let probe = format!("pid=$(cat '{}'); state=$(ps -o state= -p \"$pid\" 2>/dev/null | tr -d '[:space:]'); case \"$state\" in ''|Z*) echo gone ;; *) echo running ;; esac > '{}'", pid_file.display(), seen.display());
        assert_eq!(run_chain(&[Step::Shell(format!("sleep 60 & echo $! > '{}'; exit 0", pid_file.display())), Step::Shell(probe)]), 0);
        assert_eq!(fs::read_to_string(&seen).unwrap(), "gone\n");

        fs::remove_file(&pid_file).unwrap();
        let (forge, steps) = (PathBuf::from("/no/forge/here"), [Step::Shell(format!("sleep 60 & echo $! > '{}'; exit 4", pid_file.display())), Step::Shell("exit 0".into())]);
        let (mut run, deadline) = (Run::start(&steps, &forge), Instant::now() + Duration::from_secs(30));
        while run.poll().is_none() { assert!(Instant::now() < deadline); std::thread::sleep(run.tick()); }
        assert_eq!((run.poll(), run.poll()), (Some(4), Some(4)));
        let left: i32 = fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
        assert!((0..1000).any(|_| {
            std::thread::sleep(Duration::from_millis(2));
            (unsafe { libc::kill(left, 0) }) != 0 || fs::read_to_string(format!("/proc/{left}/stat")).is_ok_and(|s| s.rsplit_once(')').and_then(|(_, r)| r.split_ascii_whitespace().next()).is_some_and(|st| matches!(st, "Z" | "X")))
        }));
        run.stop();

        let marker = dir.path().join("started");
        let steps = [Step::Shell(format!("touch '{}'; sleep 60 & wait", marker.display())), Step::Shell("exit 9".into())];
        let (mut run, deadline) = (Run::start(&steps, &forge), Instant::now() + Duration::from_secs(30));
        while !marker.exists() { assert_eq!(run.poll(), None); assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(2)); }
        let start = Instant::now();
        run.stop();
        assert!(start.elapsed() < Duration::from_secs(2), "{:?}", start.elapsed());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn inotify_forgets_what_is_gone_or_ignored() {
        let dir = PrivateDir::new("watch-inotify").unwrap();
        let d = dir.path();
        for f in ["src/a/x.rs", "src/b/x.rs", "gen/deep/x.rs", "old/x.rs"] { write(d, f, "one"); }
        let opts = options(&[]);
        let mut w = Watcher::new(&opts, d).unwrap();
        let count = |w: &Watcher| match &w.notifier { Notifier::Inotify(watches) => Some(watches.kernel_count()), _ => None };
        if count(&w).is_none() { return; }
        assert_eq!(count(&w), Some(7));
        write(d, ".gitignore", "/gen\n");
        w.rescan(&opts);
        w.rescan(&opts);
        assert_eq!(count(&w), Some(5));
        fs::remove_dir_all(d.join("old")).unwrap();
        fs::rename(d.join("src/a"), d.join("src/c")).unwrap();
        write(d, "src/new/x.rs", "one");
        w.rescan(&opts);
        assert_eq!(count(&w), Some(5));
        while w.notifier.wait(Duration::from_millis(200)) {}
        write(d, "src/c/x.rs", "longer");
        assert!(w.notifier.wait(Duration::from_secs(20)));
        for _ in 0..3 { w.rescan(&opts); }
        assert_eq!(count(&w), Some(5));
    }
}
