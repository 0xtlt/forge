//! A no-op check for a closed, offline Go module. Only the original,
//! silent, successful build can issue a receipt. A hit returns with the
//! original executable still in place. There is no artifact restoration.
//! Unknown inputs, missing directories and large trees use cmd/go normally.
mod dir;

use super::{ForgeRun, STAGE_DIR, Setup, env_var, probes, relink, wait};
use crate::hash::Hasher;
use crate::ir_front_end::write_object;
use crate::store::{self, FileIdentity};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ExitStatus};
use std::time::SystemTime;

fn named_source(name: &str) -> bool {
    name.strip_suffix(".go").is_some_and(|stem| !stem.is_empty() && stem.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
}

// One readonly package in its module root, or one named source outside
// any module. No diagnostic flags, rebuilds, PGO overrides or external links.
fn target(args: &[String]) -> Option<&str> {
    let (sub, flags) = args.split_first()?;
    let (package, flags) = flags.split_last()?;
    if sub != "build"
        || !(package == "." || package.starts_with("./") || named_source(package))
        || package.contains("...")
        || Path::new(package).components().any(|c| c == Component::ParentDir)
    {
        return None;
    }
    let mut args = flags.iter().map(String::as_str);
    let mut output = None;
    let (mut readonly, mut vcs_off) = (false, false);
    while let Some(flag) = args.next() {
        match flag {
            "-trimpath" => {}
            "-buildvcs=false" => vcs_off = true,
            "-mod=readonly" => readonly = true,
            "-p" if args.next()?.parse::<u32>().ok()? > 0 => {}
            "-o" if output.is_none() => output = args.next(),
            _ => return None,
        }
    }
    let name = output?;
    ((readonly || named_source(package)) && vcs_off && !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c)))
        .then_some(name)
}

fn offline() -> bool {
    [("GOENV", "off"), ("GOWORK", "off"), ("GOPROXY", "off"), ("CGO_ENABLED", "0")].iter().all(|(name, value)| env_var(name).as_deref() == Some(value))
        && ["GOEXPERIMENT", "GO_EXTLINK_ENABLED", "GODEBUG", "GO111MODULE", "GOFIPS140", "GOTOOLDIR", "GOTMPDIR", "FORGE_GO_PROFILE"]
            .iter()
            .all(|name| env_var(name).is_none())
        && env_var("GOOS").is_none_or(|s| s == "darwin")
        && env_var("GOARCH").is_none_or(|s| s == "arm64")
        && env_var("FORGE_GO_NOOP").as_deref() != Some("0")
}

// Every directory entry is covered, including newly added source files,
// build constraints and downloaded module metadata. Never follow a link
// out of a tree. A dangling link stays harmless only while still dangling.
struct Tree<'a> {
    h: Hasher,
    before: SystemTime,
    left: usize,
    output: Option<&'a OsStr>,
    inspected: u64,
    buffer: Vec<u8>,
}

impl<'a> Tree<'a> {
    fn new(before: SystemTime, output: Option<&'a OsStr>) -> Self {
        Self {
            h: Hasher::derive_key("forge go input tree v2"),
            before,
            left: if output.is_some() { 4096 } else { 20000 },
            output,
            inspected: 0,
            buffer: vec![0; 64 << 10],
        }
    }

    fn stamp(&mut self, id: FileIdentity, mode: u32) -> Option<()> {
        if !id.settled(self.before) {
            return None;
        }
        let stamp = [id.dev, id.ino as u64, id.len, id.ctime as u64, id.ctime_nsec as u64, id.mtime as u64, id.mtime_nsec as u64];
        self.h.field(stamp.map(u64::to_le_bytes).as_flattened());
        self.h.field(mode.to_le_bytes());
        Some(())
    }

    fn visit(&mut self, path: &Path, depth: usize, code: bool) -> Option<()> {
        if depth > 40 {
            return None;
        }
        let mut files = dir::read(path, &mut self.buffer, &mut self.left)?;
        if depth == 0
            && let Some(output) = self.output
        {
            files.retain(|entry| entry.name != output);
        }
        self.h.field(files.len().to_le_bytes());
        for file in files {
            self.h.field(file.name.as_encoded_bytes());
            self.h.field(file.kind.to_le_bytes());
            self.stamp(file.id, file.mode)?;
            match file.kind {
                libc::S_IFDIR => self.visit(&path.join(file.name), depth + 1, code)?,
                libc::S_IFREG if code => self.check_source(path, &file.name, file.id)?,
                libc::S_IFREG => {}
                libc::S_IFLNK if !path.join(file.name).try_exists().ok()? => {}
                _ => return None,
            }
        }
        Some(())
    }

    // Reject embeds that could select the output itself, local module
    // replacements, syso files, and assembly with external includes.
    fn check_source(&mut self, dir: &Path, name: &OsStr, id: FileIdentity) -> Option<()> {
        let kind = Path::new(name).extension().and_then(OsStr::to_str);
        if kind == Some("syso") {
            return None;
        }
        if !matches!(kind, Some("go" | "s" | "S" | "h")) && name != "go.mod" {
            return Some(());
        }
        self.inspected = self.inspected.checked_add(id.len)?;
        if self.inspected > 32 << 20 {
            return None;
        }
        use std::os::unix::fs::OpenOptionsExt;
        let file = fs::File::options().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(dir.join(name)).ok()?;
        if FileIdentity::from_metadata(&file.metadata().ok()?)? != id {
            return None;
        }
        let mut bytes = Vec::with_capacity(id.len as usize);
        file.take(id.len + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() as u64 != id.len {
            return None;
        }
        if name == "go.mod" && memchr::memmem::find(&bytes, b"replace").is_some() {
            return None;
        }
        if kind == Some("go") && memchr::memmem::find(&bytes, b"go:embed").is_some() {
            return None;
        }
        if matches!(kind, Some("s" | "S" | "h")) {
            for line in bytes.split(|&c| c == b'\n') {
                if memchr::memmem::find(line, b"include").is_some() && line.trim_ascii() != b"#include \"textflag.h\"" {
                    return None;
                }
            }
        }
        self.h.field(bytes);
        Some(())
    }
}

fn distribution(root: &Path, before: SystemTime) -> Option<String> {
    // Split the two large parts of GOROOT. Every entry under src is
    // covered exactly once, including the compiler and command sources.
    let scan = |paths: &[&str]| {
        let mut tree = Tree::new(before, None);
        for &name in paths {
            let path = root.join(name);
            let md = fs::symlink_metadata(&path).ok()?;
            tree.stamp(FileIdentity::from_metadata(&md)?, md.mode())?;
            if md.is_dir() {
                tree.output = (name == "src").then_some(OsStr::new("cmd"));
                tree.visit(&path, 0, false)?;
            } else if !md.is_file() {
                return None;
            }
        }
        Some(tree.h.hex())
    };
    let other = &["go.env", "VERSION", "bin/go", "src", "pkg", "lib"];
    if env_var("GOMAXPROCS").as_deref() == Some("1") {
        return Some(scan(other)? + &scan(&["src/cmd"])?);
    }
    std::thread::scope(|s| {
        let cmd = std::thread::Builder::new().spawn_scoped(s, || scan(&["src/cmd"])).ok()?;
        Some(scan(other)? + &cmd.join().ok()??)
    })
}

// Keep the descriptor open from wait through the source recheck. An
// unrelated build can replace the pathname or rewrite the same inode.
struct Executable {
    file: fs::File,
    id: FileIdentity,
    mode: u32,
}

impl Executable {
    fn open(path: &Path) -> Option<Self> {
        let file = store::open_regular(path).ok()?;
        let md = file.metadata().ok()?;
        if md.mode() & 0o111 == 0 || md.len() > 64 << 20 || md.nlink() != 1 {
            return None;
        }
        Some(Self { file, id: FileIdentity::from_metadata(&md)?, mode: md.mode() })
    }

    fn unchanged(&self, path: &Path) -> bool {
        fs::symlink_metadata(path).ok().and_then(|md| FileIdentity::from_metadata(&md)) == Some(self.id) && FileIdentity::from_file(&self.file) == Some(self.id)
    }

    fn digest(&self, path: &Path) -> Option<String> {
        // cmd/go touches the file on every hit. Check the full identity
        // during each read, but bind the receipt to immutable fields and
        // the actual contents, so our own timestamp updates keep working.
        let mut h = blake3::Hasher::new_derive_key("forge go executable v2");
        h.update(&self.id.dev.to_le_bytes());
        h.update(&self.id.ino.to_le_bytes());
        h.update(&self.mode.to_le_bytes());
        if io::copy(&mut (&self.file).take(self.id.len + 1), &mut h).ok()? != self.id.len || !self.unchanged(path) {
            return None;
        }
        Some(h.finalize().to_hex().to_string())
    }

    fn touch(&self, path: &Path) -> Option<()> {
        if !self.unchanged(path) {
            return None;
        }
        // Like cmd/go's install action, update both timestamps for make.
        // Never follow a replacement path when changing the timestamps.
        let now = SystemTime::now();
        let _ = self.file.set_times(fs::FileTimes::new().set_accessed(now).set_modified(now));
        let current = FileIdentity::from_file(&self.file)?;
        (self.id.same_file(&current) && self.id.len == current.len && FileIdentity::from_metadata(&fs::symlink_metadata(path).ok()?) == Some(current))
            .then_some(())
    }
}

/// `vars` in order, without those that only tell whether Forge was started as
/// `cargo`: a script does the same build under either name.
fn environment(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(OsString, OsString)> {
    use crate::cargo_shim::{DEPTH_ENV, ENABLE_ENV};
    let mut vars: Vec<_> = vars.filter(|(name, _)| name != ENABLE_ENV && name != DEPTH_ENV).collect();
    vars.sort_unstable();
    vars
}

pub(super) struct Receipt {
    slot: PathBuf,
    exe: PathBuf,
    project: PathBuf,
    modules: Option<PathBuf>,
    toolchain: PathBuf,
    key: String,
    inputs: String,
    started: SystemTime,
}

impl Receipt {
    pub(super) fn new(args: &[String], run: &ForgeRun, setup: &Setup, flags: &str) -> Option<Self> {
        let name = target(args)?;
        let parallel = flags.strip_prefix("-p=").is_some_and(|n| n.parse::<u32>().is_ok_and(|j| j > 0));
        if !(flags.is_empty() || parallel)
            || !offline()
            || !relink::supported(&run.version)
            || setup.cacheprog.is_none()
            || setup.next_toolexec.is_some()
            || !setup.notes.is_empty()
        {
            return None;
        }
        let started = SystemTime::now();
        let toolchain = probes::Driver::receipt_root(&run.version)?;
        let project = env::current_dir().ok()?;
        let cache = PathBuf::from(env::var_os("GOCACHE")?);
        if !cache.is_absolute() || cache.starts_with(&project) {
            return None;
        }
        let modules = if named_source(args.last()?) {
            // In module mode a successful single-file build outside any
            // module can import only the standard library. Recheck all
            // possible module roots on both sides of the command.
            None
        } else {
            let modules = PathBuf::from(env::var_os("GOMODCACHE")?);
            if cache.starts_with(&modules)
                || !project.join("go.mod").is_file()
                || !modules.is_absolute()
                || modules.canonicalize().ok()? != modules
                || modules.starts_with(&project)
                || project.starts_with(&modules)
            {
                return None;
            }
            Some(modules)
        };
        let mut h = Hasher::derive_key("forge go build environment v1");
        h.field(project.as_os_str().as_encoded_bytes());
        h.field(toolchain.as_os_str().as_encoded_bytes());
        h.field(&run.mark);
        for arg in args {
            h.field(arg);
        }
        h.field([]);
        for (key, value) in environment(env::vars_os()) {
            h.field(key.as_encoded_bytes());
            h.field(value.as_encoded_bytes());
        }
        let key = h.hex();
        let slot = cache.join(STAGE_DIR).join("tmp").join(format!("build-{key}"));
        let exe = project.join(name);
        let mut receipt = Self { slot, exe, project, modules, toolchain, key, inputs: String::new(), started };
        receipt.inputs = receipt.sources()?;
        Some(receipt)
    }

    fn sources(&self) -> Option<String> {
        let mut tree = Tree::new(self.started, self.exe.file_name());
        tree.visit(&self.project, 0, true)?;
        if let Some(modules) = &self.modules {
            tree.output = None;
            tree.visit(modules, 0, true)?;
        } else {
            for dir in self.project.ancestors() {
                if !matches!(fs::symlink_metadata(dir.join("go.mod")), Err(e) if e.kind() == io::ErrorKind::NotFound) {
                    return None;
                }
            }
        }
        Some(tree.h.hex())
    }

    fn signature(&self, dist: &str, exe: &Executable) -> Option<String> {
        let mut h = Hasher::derive_key("forge go silent build v1");
        h.field(&self.key);
        h.field(&self.inputs);
        h.field(dist);
        h.field(exe.digest(&self.exe)?);
        Some(h.hex())
    }

    pub(super) fn hit(&self) -> Option<()> {
        let md = fs::symlink_metadata(&self.slot).ok()?;
        if !md.is_file() || md.len() != 128 || !store::Store::default_root().is_dir() {
            return None;
        }
        let mut record = [0; 128];
        store::open_regular(&self.slot).ok()?.read_exact(&mut record).ok()?;
        if record[..64] != *self.inputs.as_bytes() {
            return None;
        }
        let exe = Executable::open(&self.exe)?;
        let sig = self.signature(&distribution(&self.toolchain, self.started)?, &exe)?;
        (record[64..] == *sig.as_bytes()).then_some(())?;
        exe.touch(&self.exe)
    }

    fn save(&self, dist: &str, exe: &Executable) -> Option<()> {
        if self.sources()? != self.inputs {
            return None;
        }
        let sig = self.signature(dist, exe)?;
        let record = format!("{}{sig}", self.inputs);
        write_object(&self.slot, record.as_bytes()).ok()
    }

    pub(super) fn finish(&self, child: &mut Child) -> io::Result<ExitStatus> {
        let mut stdout = child.stdout.take().expect("piped stdout");
        let mut stderr = child.stderr.take().expect("piped stderr");
        std::thread::scope(|s| {
            let dist = s.spawn(|| distribution(&self.toolchain, self.started));
            let out = s.spawn(|| io::copy(&mut stdout, &mut io::stdout()));
            let err = s.spawn(|| io::copy(&mut stderr, &mut io::stderr()));
            let status = wait(child)?;
            if status.success()
                && let Some(exe) = Executable::open(&self.exe)
                && matches!(out.join(), Ok(Ok(0)))
                && matches!(err.join(), Ok(Ok(0)))
                && let Ok(Some(dist)) = dist.join()
            {
                self.save(&dist, &exe);
            }
            Ok(status)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::time::Duration;

    #[test]
    fn only_a_single_readonly_module_with_a_plain_output() {
        let eligible = |cmd: &str| target(&cmd.split_whitespace().map(str::to_string).collect::<Vec<_>>()).is_some();
        let base = "build -p 2 -trimpath -buildvcs=false -mod=readonly -o app ./cmd/server";
        assert!(eligible(base));
        assert!(eligible("build -trimpath -buildvcs=false -o app main.go"));
        for source in ["../main.go", "sub/main.go", "-main.go", "main.go other.go", "main.s", ".go"] {
            assert!(!eligible(&format!("build -buildvcs=false -o app {source}")), "{source}");
        }
        assert!(eligible("build -mod=readonly -buildvcs=false -o app ."));
        for option in ["-race", "-work", "-a", "-overlay=changes", "-json", "-toolexec=other", "-n", "-tags=debug", "-x", "-v"] {
            assert!(!eligible(&base.replace("-trimpath", option)), "{option}");
        }
        for (old, new) in [
            ("-p 2", "-p -a"),
            ("-o app", "-o ../app"),
            ("app", "out.go"),
            ("-mod=readonly", "-mod=mod"),
            ("-buildvcs=false", ""),
            ("./cmd/server", "./..."),
            ("./cmd/server", "./x ./y"),
        ] {
            assert!(!eligible(&base.replace(old, new)), "{new}");
        }
    }

    #[test]
    fn a_receipt_does_not_tell_forge_from_a_link_named_cargo() {
        let vars = |vars: &[(&str, &str)]| environment(vars.iter().map(|(name, value)| (name.into(), value.into())));
        let plain = vars(&[("GOFLAGS", "-p=2"), ("FORGE_GO", "1")]);
        assert_eq!(plain, [("FORGE_GO".into(), "1".into()), ("GOFLAGS".into(), "-p=2".into())]);
        for (shim, depth) in [("0", "0"), ("1", "1"), ("1", "20")] {
            let below = [("GOFLAGS", "-p=2"), ("__FORGE_CARGO_SHIM_DEPTH", depth), ("FORGE_GO", "1"), ("FORGE_EXPERIMENTAL_CARGO_SHIM", shim)];
            assert_eq!(vars(&below), plain, "{shim} {depth}");
        }
        assert_ne!(vars(&[("GOFLAGS", "-p=2"), ("FORGE_GO", "0")]), plain);
    }

    #[test]
    fn output_is_pinned_before_rechecking_inputs_and_only_the_checked_image_is_touched() {
        let tmp = PrivateDir::new("go-finish").unwrap();
        let path = tmp.path().join("app");
        let make = |p: &Path| {
            fs::write(p, "first").unwrap();
            fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
            fs::File::open(p).unwrap().set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(123)).unwrap();
        };
        make(&path);
        let fresh = || Executable::open(&path).unwrap();
        let first = fresh();
        let digest = first.digest(&path).unwrap();
        first.touch(&path).unwrap();
        assert!(path.metadata().unwrap().modified().unwrap() > SystemTime::UNIX_EPOCH + Duration::from_secs(123));
        assert_eq!(fresh().digest(&path).unwrap(), digest);
        let pinned = fresh();
        fs::write(&path, "other").unwrap();
        assert!(pinned.digest(&path).is_none());
        let pinned = fresh();
        let replacement = tmp.path().join("second");
        make(&replacement);
        fs::rename(&replacement, &path).unwrap();
        assert!(pinned.digest(&path).is_none());
        assert!(pinned.touch(&path).is_none());
        assert_eq!(path.metadata().unwrap().modified().unwrap(), SystemTime::UNIX_EPOCH + Duration::from_secs(123));
        assert_ne!(fresh().digest(&path).unwrap(), digest);
        fs::rename(&path, &replacement).unwrap();
        symlink(&replacement, &path).unwrap();
        assert!(Executable::open(&path).is_none());
    }

    #[test]
    fn files_directories_external_inputs_and_restored_timestamps() {
        let tmp = PrivateDir::new("go-tree").unwrap();
        let dir = tmp.path();
        let stamp = || {
            let mut t = Tree::new(SystemTime::now() + Duration::from_secs(3), Some(OsStr::new("app")));
            t.visit(dir, 0, true)?;
            Some(t.h.hex())
        };
        let src = dir.join("main.go");
        fs::write(&src, "package main\nvar x = 1\n").unwrap();
        let time = src.metadata().unwrap().modified().unwrap();
        let initial = stamp().unwrap();
        let exe = dir.join("app");
        fs::write(&exe, "image").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(stamp().unwrap(), initial);
        let image = Executable::open(&exe).unwrap().digest(&exe).unwrap();
        fs::write(&exe, "other").unwrap();
        assert_ne!(Executable::open(&exe).unwrap().digest(&exe).unwrap(), image);
        fs::write(&src, "package main\nvar x = 2\n").unwrap();
        fs::File::options().write(true).open(&src).unwrap().set_modified(time).unwrap();
        let edited = stamp().unwrap();
        assert_ne!(initial, edited);
        fs::create_dir(dir.join("pkg")).unwrap();
        assert_ne!(stamp().unwrap(), edited);
        let dep = dir.join("pkg/new.go");
        fs::write(&dep, "package pkg").unwrap();
        let added = stamp().unwrap();
        fs::remove_file(&dep).unwrap();
        assert_ne!(stamp().unwrap(), added);
        symlink(&src, &dep).unwrap();
        assert!(stamp().is_none());
        fs::remove_file(&dep).unwrap();
        for (name, body) in
            [("go.mod", "replace mod => ../other"), ("input.go", "//go:embed *"), ("external.s", "#include \"../other.h\""), ("custom.syso", "asm")]
        {
            let path = dir.join(name);
            fs::write(&path, body).unwrap();
            assert!(stamp().is_none(), "{name}");
            fs::remove_file(&path).unwrap();
        }
    }
}
