//! A closed local workspace can use the same release receipt as a single
//! package. Cover the entire member trees, including unselected members,
//! rather than trying to reproduce Blood's dependency or wildcard resolution.
use super::{FileIdentity, Hasher, absent, files, regular};
use crate::forge_blood::checks;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

// Named by the directory inode and the output basename, independently
// of the database key, slot and store. An abstract socket needs no file
// in the source tree and is released even after a crash.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn lock_output(path: &Path) -> Option<fs::File> {
    use std::os::fd::OwnedFd;
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixDatagram};
    let path = std::path::absolute(path).ok()?;
    let dir = path.parent()?.metadata().ok()?;
    let mut h = Hasher::derive_key("forge blood workspace output lock v1");
    h.field(dir.dev().to_le_bytes());
    h.field(dir.ino().to_le_bytes());
    h.field(path.file_name()?.as_encoded_bytes());
    let addr = SocketAddr::from_abstract_name(h.hex().as_bytes()).ok()?;
    loop {
        match UnixDatagram::bind_addr(&addr) {
            Ok(socket) => return Some(fs::File::from(OwnedFd::from(socket))),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                if crate::ir_front_end::caught_signal().is_some() {
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

// Recognize just a literal list of relative directories and trailing globs.
// No interpolation, escaping, parent components, dot directories or aliases.
fn members(source: &str) -> Option<Vec<&str>> {
    let source = declaration(source)?;
    let fields = source
        .strip_prefix("Workspace")?
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?
        .trim();
    let list = fields
        .strip_prefix("members")?
        .trim()
        .strip_prefix(':')?
        .trim()
        .strip_prefix('[')?
        .strip_suffix(']')?;
    let mut roots = Vec::new();
    for item in list.split(',') {
        let path = item.trim().strip_prefix('"')?.strip_suffix('"')?;
        let root = path
            .strip_suffix("/**")
            .or_else(|| path.strip_suffix("/*"))
            .unwrap_or(path);
        if roots.len() >= 128
            || root.split('/').any(|s| {
                s.is_empty()
                    || !s
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            })
        {
            return None;
        }
        roots.push(root);
    }
    Some(roots)
}

fn declaration(mut s: &str) -> Option<&str> {
    while s.trim_start().starts_with("///") {
        s = s.trim_start().split_once('\n')?.1;
    }
    Some(s.trim())
}

fn read(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let file = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > limit {
        return None;
    }
    let id = FileIdentity::from_metadata(&meta)?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    (&file).take(limit + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 == meta.len() && FileIdentity::from_file(&file)? == id).then_some(bytes)
}

// A pre-existing writable MAP_SHARED page can change again without a
// fault or another ctime update. While binding bytes to a settled version,
// exclude all existing writers, including mappings whose fd was closed.
// On these local filesystems a subsequent write or first write fault
// advances that version. A lease is held only during a single file read.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn read_version(path: &Path, limit: u64) -> Option<Vec<u8>> {
    use std::os::fd::AsRawFd;
    let mut file = crate::store::open_nonblocking(path, true).ok()?;
    let fd = file.as_raw_fd();
    let mut fs = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: fd is open throughout and fstatfs initializes fs on success.
    let kind = unsafe {
        if libc::fstatfs(fd, fs.as_mut_ptr()) != 0 {
            return None;
        }
        fs.assume_init().f_type
    };
    if !matches!(
        kind,
        libc::TMPFS_MAGIC | libc::EXT4_SUPER_MAGIC | libc::BTRFS_SUPER_MAGIC
    ) {
        return None;
    }
    // F_SETSIG on Linux x86-64. Use the ignored SIGURG for a break
    // request instead of the default fatal SIGIO. F_GETLEASE detects it.
    const SETSIG: libc::c_int = 10;
    // SAFETY: all commands take an integer argument on this live fd.
    unsafe {
        if libc::fcntl(fd, SETSIG, libc::SIGURG) != 0
            || libc::fcntl(fd, libc::F_SETLEASE, libc::F_RDLCK) != 0
        {
            return None;
        }
    }
    let id = FileIdentity::from_file(&file)?;
    if id.len > limit {
        return None;
    }
    let mut bytes = vec![0; id.len as usize];
    file.read_exact(&mut bytes).ok()?;
    if FileIdentity::from_file(&file)? != id
        || FileIdentity::from_metadata(&regular(path)?)? != id
        // SAFETY: query this descriptor before dropping the lease.
        || unsafe { libc::fcntl(fd, libc::F_GETLEASE) } != libc::F_RDLCK
    {
        return None;
    }
    Some(bytes)
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn read_version(_: &Path, _: u64) -> Option<Vec<u8>> {
    None
}

// Blood validates the actual syntax. Exclude every explicit dependency
// source, custom root and batch. Only local edges can remain. Native jobs
// and nonstandard link recipes independently veto publication.
fn package(path: &Path, h: &mut Hasher) -> Option<String> {
    let text = String::from_utf8(read(path, 256 * 1024)?).ok()?;
    let fields = declaration(&text)?.strip_prefix("Package")?;
    for line in fields.lines().map(str::trim) {
        if line != "src: \".\""
            && line
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|token| matches!(token, "src" | "source" | "batches"))
        {
            return None;
        }
    }
    h.field(&text);
    Some(text)
}

// Ffi can grant symbols without compiling anything. When a workspace
// also has packages with native sources, require an explicit entry and
// a literal, unambiguous set of local edges. Include test dependencies
// as well. This check can only veto a receipt, never shorten the tree
// inventory or exempt an input from the independent object proof.
fn no_native_sources(request: &str, manifests: &[String]) -> Option<()> {
    if !manifests.iter().any(|text| text.contains("c_sources")) {
        return Some(());
    }
    let mut packages = BTreeMap::new();
    let mut entry = None;
    for text in manifests {
        let fields = declaration(text)?
            .strip_prefix("Package")?
            .trim()
            .strip_prefix('{')?;
        let mut words = fields
            .lines()
            .filter(|s| !s.trim_start().starts_with("//"))
            .flat_map(|line| line.split(|c: char| c.is_whitespace() || "{}[],:".contains(c)))
            .filter(|w| !w.is_empty());
        let literal = |word: &str| {
            let value = word.strip_prefix('"')?.strip_suffix('"')?;
            (!value.is_empty()
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)))
            .then(|| value.to_owned())
        };
        if words.next()? != "name" {
            return None;
        }
        let name = literal(words.next()?)?;
        let mut deps = Vec::new();
        let mut edges = 0;
        while let Some(word) = words.next() {
            match word {
                "Dep" => edges += 1,
                "name" => deps.push(literal(words.next()?)?),
                "entry"
                    if literal(words.next()?)? == request
                        && entry.replace(name.clone()).is_some() =>
                {
                    return None;
                }
                _ => {}
            }
        }
        if deps.len() != edges
            || packages
                .insert(name, (fields.contains("c_sources"), deps))
                .is_some()
        {
            return None;
        }
    }
    let mut pending = vec![entry?];
    if packages.contains_key("std") {
        pending.push("std".into());
    }
    let mut seen = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if seen.insert(name.clone()) {
            let (native, deps) = packages.get(&name)?;
            if *native {
                return None;
            }
            pending.extend(deps.iter().cloned());
        }
    }
    Some(())
}

struct Tree {
    started: SystemTime,
    entries: AtomicUsize,
    bytes: AtomicUsize,
}

impl Tree {
    fn walk(
        &self,
        path: PathBuf,
        h: &mut Hasher,
        sources: &mut Vec<PathBuf>,
        manifests: &mut Vec<String>,
        depth: u8,
    ) -> Option<()> {
        if depth == 0 {
            return None;
        }
        if self.entries.fetch_add(1, Ordering::Relaxed) >= 16_384 {
            return None;
        }
        let name = path.file_name()?.to_str()?;
        let meta = fs::symlink_metadata(&path).ok()?;
        let id = FileIdentity::from_metadata(&meta)?;
        // As for the product and standard packs, never trust an
        // identity within the filesystem's timestamp resolution.
        if !id.settled(self.started) || !meta.is_dir() && !meta.is_file() {
            return None;
        }
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(id.stamp_string());
        h.field(meta.mode().to_le_bytes());
        if meta.is_dir() {
            for child in files(&path)? {
                self.walk(child, h, sources, manifests, depth - 1)?;
            }
        } else if name == "package.blood" {
            manifests.push(package(&path, h)?);
        } else if name.ends_with(".blood") {
            let size = usize::try_from(meta.len()).ok()?;
            if size > 4 * 1024 * 1024
                || name == "workspace.blood"
                || self.bytes.fetch_add(size, Ordering::Relaxed) + size > 512 * 1024 * 1024
            {
                return None;
            }
            sources.push(path);
        } else if !name.is_ascii() {
            // In particular, never miss an alternate source extension.
            return None;
        }
        Some(())
    }
}

pub(super) fn snapshot(
    cwd: &Path,
    request: &str,
    output: &str,
    h: &mut Hasher,
) -> Option<Vec<PathBuf>> {
    let started = SystemTime::now();
    let manifest = cwd.join("workspace.blood");
    if !absent(&cwd.join("package.lock"))
        || !absent(&cwd.join(".blood"))
        || !absent(&cwd.join(request))
        || output == request
        || output == "package.lock"
        || !output.is_ascii()
    {
        return None;
    }
    let text = String::from_utf8(read(&manifest, 256 * 1024)?).ok()?;
    h.field("workspace");
    h.field(&text);
    // The checkout root can hold a grant but no source of its own.
    for path in files(cwd)? {
        let name = path.file_name()?.to_str()?;
        if name == output {
            regular(&path)?;
            continue;
        }
        let md = fs::symlink_metadata(&path).ok()?;
        if !name.is_ascii() || !md.is_file() && !md.is_dir() {
            return None;
        }
        h.field(name);
        h.field(md.mode().to_le_bytes());
        if matches!(name, "workspace.blood" | "package.blood") {
            let id = FileIdentity::from_metadata(&md)?;
            if !id.settled(started) {
                return None;
            }
            h.field(id.stamp_string());
        }
        if name == "package.blood" {
            if package(&path, h)?.contains("c_sources") {
                return None;
            }
        } else if name.ends_with(".blood") && name != "workspace.blood" {
            return None;
        }
    }
    let tree = Tree {
        started,
        entries: AtomicUsize::new(0),
        bytes: AtomicUsize::new(0),
    };
    // Distribute immediate subtrees, so one recursive wildcard cannot
    // monopolize the scan. Verify every component before descending.
    let mut entries = Vec::new();
    for root in members(&text)? {
        let mut dir = cwd.to_owned();
        for component in root.split('/') {
            dir.push(component);
            let md = fs::symlink_metadata(&dir).ok()?;
            if !md.is_dir() {
                return None;
            }
            let id = FileIdentity::from_metadata(&md)?;
            if !id.settled(started) {
                return None;
            }
            h.field(id.stamp_string());
        }
        entries.extend(files(&dir)?);
        if entries.len() > 16_384 {
            return None;
        }
    }
    let parts = checks::collect(&entries, |path| {
        let mut part = Hasher::derive_key("forge blood workspace subtree v1");
        let mut sources = Vec::new();
        let mut manifests = Vec::new();
        tree.walk(path.clone(), &mut part, &mut sources, &mut manifests, 24)?;
        Some((part.hex(), sources, manifests))
    })?;
    let mut paths = Vec::new();
    let mut manifests = Vec::new();
    for (digest, sources, packages) in parts {
        h.field(digest);
        paths.extend(sources);
        manifests.extend(packages);
    }
    no_native_sources(request, &manifests)?;
    Some(paths)
}

// Is the token inside a quoted diagnostic or other string literal?
fn quoted(prefix: &[u8]) -> bool {
    let mut string = false;
    let mut chars = prefix.iter();
    while let Some(&c) = chars.next() {
        match c {
            b'"' => string = !string,
            b'\\' if string => {
                chars.next();
            }
            _ => {}
        }
    }
    string
}

// Bind every member's bytes before invoking Blood and verify them again
// before publishing. Any lease refusal, opaque input or change is a miss.
pub(super) fn closed(sources: &[PathBuf]) -> Option<String> {
    let hashes = checks::collect(sources, |path| {
        let source = read_version(path, 4 * 1024 * 1024)?;
        // A standalone compile-time expression is opaque. Qualified
        // identifiers, quoted text and documentation do not introduce one.
        for at in memchr::memmem::find_iter(&source, b"comptime") {
            let word = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
            if source[..at].last().is_some_and(|b| word(b) || *b == b'.')
                || source.get(at + 8).is_some_and(word)
            {
                continue;
            }
            let start = memchr::memrchr(b'\n', &source[..at]).map_or(0, |i| i + 1);
            let line = source[start..at].trim_ascii_start();
            if !line.starts_with(b"//") && !quoted(line) {
                return None;
            }
        }
        for at in memchr::memchr_iter(b'@', &source) {
            if source[at..].starts_with(b"@include") || source[at..].starts_with(b"@embed") {
                let start = memchr::memrchr(b'\n', &source[..at]).map_or(0, |i| i + 1);
                if !source[start..at].trim_ascii_start().starts_with(b"//") {
                    return None;
                }
            }
        }
        Some(blake3::hash(&source))
    })?;
    let mut h = Hasher::derive_key("forge blood workspace source bytes v1");
    for (path, hash) in sources.iter().zip(hashes) {
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(hash.as_bytes());
    }
    Some(h.hex())
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "../../../../tests/blood/leases.rs"]
mod leases;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_closed_relative_member_lists_are_eligible() {
        assert_eq!(
            members("/// note\nWorkspace { members: [\"app\", \"pkg/**\", \"lib/*\"] }"),
            Some(vec!["app", "pkg", "lib"])
        );
        for name in [
            "..",
            "a/../b",
            "/tmp/tool",
            "a//b",
            "$other",
            ".git",
            "*",
            "x/*/y",
        ] {
            assert!(members(&format!("Workspace {{ members: [\"{name}\"] }}")).is_none());
        }
        assert!(members("Workspace { members: [\"app\"], extra: [] }").is_none());
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn an_existing_writable_mapping_cannot_seed_a_version_proof() {
        use std::os::fd::AsRawFd;
        let temp = crate::private_tmp::PrivateDir::new("mapping").unwrap();
        let paths = [temp.path().join("source.blood")];
        fs::write(&paths[0], b"value").unwrap();
        let supported = leases::supported(&paths[0]);
        let file = fs::File::options()
            .read(true)
            .write(true)
            .open(&paths[0])
            .unwrap();
        // SAFETY: the live read/write file covers all five mapped bytes.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                5,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(addr, libc::MAP_FAILED);
        drop(file);
        for byte in *b"ab" {
            // SAFETY: the first byte is writable until munmap below.
            unsafe { addr.cast::<u8>().write_volatile(byte) };
            assert!(closed(&paths).is_none());
        }
        // SAFETY: unmap the original region exactly once.
        assert_eq!(unsafe { libc::munmap(addr, 5) }, 0);
        if !supported {
            assert!(closed(&paths).is_none());
            return;
        }
        let proof = closed(&paths).unwrap();
        fs::write(&paths[0], b"value").unwrap();
        assert_ne!(closed(&paths).unwrap(), proof);
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn output_lock_is_shared_across_directory_aliases_only_for_the_same_name() {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let temp = crate::private_tmp::PrivateDir::new("outputs").unwrap();
        let alias = temp.path().join("alias");
        std::os::unix::fs::symlink(temp.path(), &alias).unwrap();
        let first = lock_output(&temp.path().join("app")).unwrap();
        let _other = lock_output(&alias.join("other")).unwrap();
        std::thread::scope(|scope| {
            let (send, receive) = channel();
            scope.spawn(move || send.send(lock_output(&alias.join("app")).unwrap()).unwrap());
            assert!(receive.recv_timeout(Duration::from_millis(50)).is_err());
            drop(first);
            receive.recv_timeout(Duration::from_secs(5)).unwrap();
        });
    }

    #[test]
    fn a_native_dependency_disqualifies_a_clean_ir_build() {
        let mut packages = vec![
            r#"Package { name: "app", entry: "app.main", deps: [Dep { name: "calc" }] }"#
                .to_owned(),
            r#"Package { name: "calc", ffi: Ffi { symbols: ["compute"] } }"#.to_owned(),
            r#"Package { name: "host", ffi: Ffi { common: Link { c_sources: ["host.c"] } } }"#
                .to_owned(),
        ];
        assert!(no_native_sources("app.main", &packages).is_some());
        assert!(no_native_sources("unknown.main", &packages).is_none());
        packages[1] = r#"Package { name: "calc", deps: [Dep { name: "host" }] }"#.into();
        assert!(no_native_sources("app.main", &packages).is_none());
        packages[1] = r#"Package { name: "calc", deps: [Dep { name: variable }] }"#.into();
        assert!(no_native_sources("app.main", &packages).is_none());
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn external_sources_and_opaque_inputs_require_the_frontend() {
        let temp = crate::private_tmp::PrivateDir::new("workspace").unwrap();
        let package_file = temp.path().join("package.blood");
        let mut h = Hasher::derive_key("workspace test");
        for field in [
            r#"deps: [Dep { name: "lib", source: .Path { path: "../lib" } }]"#,
            r#"src: "other""#,
            "batches: []",
        ] {
            fs::write(
                &package_file,
                format!("Package {{ name: \"app\"\n{field}\n}}"),
            )
            .unwrap();
            assert!(package(&package_file, &mut h).is_none());
        }
        let supported = leases::supported(&package_file);
        let files = [temp.path().join("main.blood")];
        for source in [
            "const a = @include_bytes(x)",
            "@embed(file)",
            "comptime { f() }",
        ] {
            fs::write(&files[0], source).unwrap();
            assert!(closed(&files).is_none());
        }
        fs::write(
            &files[0],
            "/// @include_bytes(x)\nnamespace test.comptime\n",
        )
        .unwrap();
        assert_eq!(closed(&files).is_some(), supported);
        fs::write(&files[0], r#"let s = "text\0--comptime\" diagnostic""#).unwrap();
        assert_eq!(closed(&files).is_some(), supported);
        fs::write(&files[0], r#"let s = "quoted\" text"; comptime { f() }"#).unwrap();
        assert!(closed(&files).is_none());
        fs::remove_file(&files[0]).unwrap();
        std::os::unix::fs::symlink(&package_file, &files[0]).unwrap();
        assert!(closed(&files).is_none());
    }
}
