//! Reuse a silent one-object Zig link, or relink verified MOVZ immediates
//! when the rest of a single-source object's bytes are identical.
//! Source edits always go through the ordinary object key and compilation.
//! Only the fixed Apple Silicon libSystem link in Build::link is eligible.
mod layout;

use super::{Build, FileIdentity, Key, Objects, Plan, Store, ZIG_ENV, probes};
use crate::hash::{self, Hasher};
use crate::private_tmp::PrivateDir;
use crate::store;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

const IMAGES: Objects = Objects { crate_name: "zig", output: "zig-executable", made_by: "ZIG_LINK", compiler: "zig", bad: "zig-link-bad" };

const LAYOUTS: Objects = Objects { crate_name: "zig", output: "zig-layout", made_by: "ZIG_LAYOUT", compiler: "zig", bad: "zig-layout-bad" };

pub(super) fn sdk() -> Option<PathBuf> {
    for name in ["xcrun", "xcode-select"] {
        let path = std::env::split_paths(&std::env::var_os("PATH")?).map(|p| p.join(name)).find(|p| p.is_file())?;
        if path != Path::new("/usr/bin").join(name) {
            return None;
        }
    }
    let selected = crate::child::output(Command::new("/usr/bin/xcode-select").arg("--print-path")).ok()?;
    if !selected.status.success() || !selected.stderr.is_empty() {
        return None;
    }
    let out = crate::child::output(Command::new("/usr/bin/xcrun").args(["--sdk", "macosx", "--show-sdk-path"])).ok()?;
    if !out.status.success() || !out.stderr.is_empty() {
        return None;
    }
    let path = PathBuf::from(std::str::from_utf8(&out.stdout).ok()?.trim_end());
    if !path.is_absolute() || path.extension()? != "sdk" {
        return None;
    }
    Some(path)
}

pub(super) fn sdk_key(h: &mut Hasher, sdk: &Path) -> Option<()> {
    h.field(sdk.as_os_str().as_encoded_bytes());
    h.field(sdk.canonicalize().ok()?.as_os_str().as_encoded_bytes());
    // Zig's default native SDK provides the complete libSystem
    // umbrella, including the reexported interfaces, in one TBD.
    for file in ["SDKSettings.json", "SDKSettings.plist", "usr/lib/libSystem.tbd"] {
        h.field(fs::read(sdk.join(file)).ok()?);
    }
    for file in ["usr/lib/libSystem.dylib", "usr/lib/libSystem.a"] {
        if sdk.join(file).try_exists().ok()? {
            return None;
        }
    }
    Some(())
}

pub(super) fn native_environment() -> bool {
    !(ZIG_ENV
        .iter()
        .chain(&["ZIG_SYSTEM_LINKER_HACK", "ZIG_LIBC_INCLUDE_DIR", "MACOSX_DEPLOYMENT_TARGET", "ZIG_LIB_DIR"])
        .any(|k| std::env::var_os(k).is_some())
        || std::env::vars_os().any(|(k, _)| k.as_encoded_bytes().starts_with(b"DYLD_")))
}

fn target(build: &Build<'_>, plan: &Plan) -> Option<PathBuf> {
    let target = match plan.emit {
        Some(i) => build.args[i].strip_prefix("-femit-bin=")?,
        None => &plan.name,
    };
    let path = PathBuf::from(target);
    if target.is_empty() || target.ends_with('/') || target.ends_with("/.") || target.contains(['\n', '\r']) || !native_environment() {
        return None;
    }
    Some(path)
}

pub(super) fn missing(build: &Build<'_>, plan: &Plan) -> Option<PathBuf> {
    let path = target(build, plan)?;
    fs::symlink_metadata(&path).is_err_and(|e| e.kind() == io::ErrorKind::NotFound).then_some(path)
}

// Keep the link private until all reads are complete. The last operation
// is a no-replace publication on the destination file system. In particular
// no cache write ever reads a path shared with another build.
struct Output {
    _dir: PrivateDir,
    file: PathBuf,
    destination: PathBuf,
}

impl Output {
    fn new(destination: PathBuf) -> Option<Self> {
        let path = std::path::absolute(&destination).ok()?;
        let parent = path.parent()?;
        let dir = match PrivateDir::new_in(parent, "zig-link") {
            Ok(dir) => dir,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                let dir = PrivateDir::new("zig-link").ok()?;
                if fs::metadata(dir.path()).ok()?.dev() != fs::metadata(parent).ok()?.dev() {
                    return None;
                }
                dir
            }
            Err(_) => return None,
        };
        let file = dir.path().join(path.file_name()?);
        file.to_str()?;
        Some(Self { _dir: dir, file, destination })
    }

    fn publish(&self) -> io::Result<()> {
        fs::hard_link(&self.file, &self.destination)
    }

    fn write(&self, bytes: &[u8]) -> io::Result<()> {
        // Match Zig, including a group-writable or restrictive umask.
        let mut f = fs::File::options().write(true).create_new(true).mode(0o777).open(&self.file)?;
        f.write_all(bytes)
    }
}

pub(super) struct Image {
    store: Store,
    output: Output,
    id: String,
    sdk: PathBuf,
    layout: Option<layout::Layout>,
}

impl Image {
    pub(super) fn query(build: &Build<'_>, plan: &Plan, key: &Key, object: &Path, ready: Option<PathBuf>) -> Option<Self> {
        let path = missing(build, plan)?;
        let (id, sdk, layout) = Self::identity(build, key, object, ready)?;
        let store = Store::open(&Store::default_root()).ok()?;
        Some(Self { store, output: Output::new(path)?, id, sdk, layout })
    }

    fn identity(build: &Build<'_>, key: &Key, object: &Path, ready: Option<PathBuf>) -> Option<(String, PathBuf, Option<layout::Layout>)> {
        if !key.compiler.valid() {
            return None;
        }
        let mut h = Hasher::derive_key("forge zig libSystem link inputs v3");
        key.compiler.key(&mut h, "libSystem");
        h.field(probes::apple::key(&Command::new(&build.zig), "link")?);
        h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
        h.field(std::env::var_os("PATH")?.as_encoded_bytes());
        for arg in build.args {
            h.field(arg);
        }
        h.field([]);
        let sdk = ready.or_else(sdk)?;
        sdk_key(&mut h, &sdk)?;
        let common = h.hex();
        let mut bytes = fs::read(object).ok()?;
        let mut exact = Hasher::derive_key("forge zig libSystem image v3");
        exact.field(&common);
        exact.field(&bytes);
        let layout = if key.files.len() == 1 { layout::Layout::read(&common, object, &mut bytes) } else { None };
        Some((exact.hex(), sdk, layout))
    }

    pub(super) fn redirect(&self, plan: &Plan, args: &mut Vec<String>) {
        let emit = format!("-femit-bin={}", self.output.file.display());
        match plan.emit {
            Some(i) => args[i] = emit,
            None => args.push(emit),
        }
        args.push("--verbose-link".into());
    }

    pub(super) fn publish(&self, relink: impl FnOnce() -> super::End) -> Result<(), super::End> {
        publish_or(&self.output.destination, self.output.publish(), relink)
    }

    fn read(&self) -> Option<Vec<u8>> {
        let f = store::open_regular(&self.output.file).ok()?;
        let initial = FileIdentity::from_file(&f)?;
        let len = f.metadata().ok()?.len();
        if len > 16 << 20 {
            return None;
        }
        let mut bytes = Vec::with_capacity(len as usize);
        f.take(len + 1).read_to_end(&mut bytes).ok()?;
        let md = fs::symlink_metadata(&self.output.file).ok()?;
        (bytes.len() as u64 == len && md.is_file() && FileIdentity::from_metadata(&md)? == initial).then_some(bytes)
    }

    fn load(&self, cache: &Objects, id: &str) -> Option<Vec<u8>> {
        for (path, m) in self.store.manifests(id) {
            let [out] = m.outputs.as_slice() else { continue };
            if m.crate_name != cache.crate_name
                || out.size > 16 << 20
                || out.rel != cache.output
                || path.file_name()?.to_str()? != out.sha
                || !m.env.iter().any(|(k, v)| k == cache.made_by && v.as_ref() == Some(&Self::binding(id, &out.sha)))
            {
                continue;
            }
            let bytes = self.store.read_blob(&out.sha).ok()?;
            if out.size != bytes.len() as u64 {
                return None;
            }
            self.store.touch(&path);
            return Some(bytes);
        }
        None
    }

    pub(super) fn restore(&self) -> Option<&'static str> {
        if let Some(bytes) = self.load(&IMAGES, &self.id) {
            self.output.write(&bytes).ok()?;
            return Some("identical object");
        }
        let layout = self.layout.as_ref()?;
        let mut bytes = self.load(&LAYOUTS, &layout.id)?;
        layout.apply(&mut bytes, true)?;
        self.output.write(&bytes).ok()?;
        self.keep(&IMAGES, &self.id, &bytes);
        Some("relinked arm64 immediates")
    }

    fn keep(&self, cache: &Objects, id: &str, bytes: &[u8]) {
        let _ = cache.put(&self.store, id, bytes, &Self::binding(id, &hash::hex_of(bytes)), &[]);
    }

    fn binding(id: &str, blob: &str) -> String {
        let mut h = Hasher::derive_key("forge zig image binding v1");
        h.field(id);
        h.field(blob);
        h.hex()
    }

    // Only keep the exact argument sequence. If Zig added another file,
    // a search path or a runtime archive, the key would not cover it.
    pub(super) fn finish(&self, build: &Build<'_>, key: &Key, object: &Path, out: &mut std::process::Output) {
        let prefix = "zig ld -dynamic -platform_version macos ";
        let tail = format!(" -syslibroot {} -dead_strip -e _main -o {} {} -lSystem\n", self.sdk.display(), self.output.file.display(), object.display());
        let exact = out.stdout.is_empty()
            && std::str::from_utf8(&out.stderr)
                .ok()
                .and_then(|s| s.strip_prefix(prefix)?.strip_suffix(&tail))
                .is_some_and(|s| s.split_ascii_whitespace().count() == 2 && s.bytes().all(|c| c.is_ascii_digit() || c == b'.' || c == b' '));
        let mut stderr = Vec::new();
        for line in out.stderr.split_inclusive(|c| *c == b'\n') {
            if !line.starts_with(b"zig ld ") {
                stderr.extend_from_slice(line)
            }
        }
        out.stderr = stderr;
        if exact
            && let Some(mut bytes) = self.read()
            && Self::identity(build, key, object, None).is_some_and(|(id, _, _)| id == self.id)
        {
            self.keep(&IMAGES, &self.id, &bytes);
            if let Some(layout) = &self.layout
                && layout.apply(&mut bytes, false).is_some()
            {
                self.keep(&LAYOUTS, &layout.id, &bytes);
            }
        }
    }
}

// A destination that appeared during the link belongs to someone else.
// On file systems without hard links, have Zig write its ordinary output.
// The second link has no image key, so it cannot publish or retry again.
fn publish_or(path: &Path, result: io::Result<()>, relink: impl FnOnce() -> super::End) -> Result<(), super::End> {
    match result {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            eprintln!("forge zig: cannot publish {}: {e}", path.display());
            Err(super::End::Code(1))
        }
        Err(_) => Err(relink()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn relink_on_a_volume_without_hard_links_but_never_replace_a_competing_output() {
        use super::super::End;
        let path = Path::new("app");
        for errno in [libc::ENOTSUP, libc::EOPNOTSUPP, libc::EPERM, libc::EXDEV] {
            let error = io::Error::from_raw_os_error(errno);
            assert!(matches!(publish_or(path, Err(error), || End::Code(42)), Err(End::Code(42))), "{errno}");
        }
        let never = || panic!("unexpected second link");
        assert!(publish_or(path, Ok(()), never).is_ok());
        assert!(matches!(publish_or(path, Err(io::ErrorKind::AlreadyExists.into()), never), Err(End::Code(1))));
    }

    #[test]
    fn concurrent_publishers_never_exchange_bytes_or_replace_a_late_destination() {
        let temp = PrivateDir::new("zig-publish").unwrap();
        let path = temp.path().join("app");
        let a = Output::new(path.clone()).unwrap();
        let b = Output::new(path.clone()).unwrap();
        assert_ne!(a.file, b.file);
        assert_eq!(a.file.file_name(), path.file_name());
        a.write(b"first").unwrap();
        b.write(b"second").unwrap();
        b.publish().unwrap();
        assert_eq!(a.publish().unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&a.file).unwrap(), b"first");
        assert_eq!(fs::read(&path).unwrap(), b"second");
        fs::remove_file(&path).unwrap();
        symlink("missing", &path).unwrap();
        assert_eq!(a.publish().unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert!(path.is_symlink());
        assert!(!temp.path().join("missing").exists());
    }
}
