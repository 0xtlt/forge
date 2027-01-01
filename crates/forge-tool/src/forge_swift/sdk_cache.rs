//! Prepare a fresh Swift Build SDK stat cache during package planning.
//! The normal build task always runs and validates the file. Only a
//! matching task in the new build manifest can receive the completed file.

use std::ffi::CString;
use std::fs;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::ir_front_end::{Say, spawn_and_wait};
use crate::private_tmp::PrivateDir;

pub(super) struct Cache {
    tool: PathBuf,
    alias: Option<PathBuf>,
    sdk: PathBuf,
    out: PathBuf,
}

/// xcrun selects the versioned SDK alias for Swift by name. An
/// absolute tool path otherwise gives the program the unversioned path.
pub(super) fn default_sdk(frontend: &Path) -> Option<PathBuf> {
    if std::env::var_os("SDKROOT").is_some() || !frontend.ends_with("XcodeDefault.xctoolchain/usr/bin/swift-frontend") {
        return None;
    }
    let sdks = frontend.ancestors().nth(5)?.join("Platforms/MacOSX.platform/Developer/SDKs");
    let default = sdks.join("MacOSX.sdk");
    let settings: serde_json::Value = serde_json::from_slice(&fs::read(default.join("SDKSettings.json")).ok()?).ok()?;
    let version = settings["Version"].as_str()?;
    if !version.split('.').all(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let sdk = sdks.join(format!("MacOSX{version}.sdk"));
    if sdk.canonicalize().ok()? != default.canonicalize().ok()? {
        return None;
    }
    Some(sdk)
}

/// Do not run any program named by a package. Only use the selected Xcode
/// tool and the versioned alias of its default platform SDK.
impl Cache {
    pub(super) fn plan(args: &[String], frontend: &Path, scratch: &Path, driver: Option<&super::mirror::Mirror>) -> Option<Self> {
        if !matches!(args.first()?.as_str(), "build" | "test")
            || !super::probes::eligible(args)
            || args.iter().any(|a| {
                matches!(
                    a.split('=').next(),
                    Some(
                        "--build-system"
                            | "--arch"
                            | "--skip-build"
                            | "--list-tests"
                            | "--show-codecov-path"
                            | "--print-manifest-job-graph"
                            | "--print-pif-manifest-graph"
                            | "-Xxcbuild"
                            | "-sdk"
                            | "--dry-run"
                            | "list"
                    )
                )
            })
            || scratch.join("out").try_exists().ok()?
            || scratch.join("release.yaml").try_exists().ok()?
            || scratch.join("debug.yaml").try_exists().ok()?
        {
            return None;
        }
        let tool = frontend.with_file_name("clang-stat-cache");
        let sdk = default_sdk(frontend)?;
        if !tool.is_file() {
            return None;
        }
        let out = scratch.parent()?.canonicalize().ok()?.join(scratch.file_name()?).join("out");
        let alias = driver.map(|m| m.root().join("usr/bin/clang-stat-cache"));
        Some(Self { tool, alias, sdk, out })
    }

    /// The optional work must not outlive an early failure or interrupt.
    pub(super) fn run(self, command: &mut Command, say: Say) -> io::Result<ExitStatus> {
        std::thread::scope(|scope| {
            let (done, cancel) = mpsc::channel();
            let worker = std::thread::Builder::new().name("swift-sdk".into()).spawn_scoped(scope, move || self.prepare(&cancel));
            if worker.is_ok() {
                say.line(format_args!("preparing the SDK stat cache during package planning"));
            }
            let status = spawn_and_wait(command);
            drop(done);
            if worker.is_ok_and(|thread| matches!(thread.join(), Ok(Some(())))) {
                say.line(format_args!("prepared the SDK stat cache for Swift Build to validate"));
            }
            status
        })
    }

    fn prepare(&self, cancel: &Receiver<()>) -> Option<()> {
        let temp = PrivateDir::new("swift-sdk").ok()?;
        let file = temp.path().join("stat");
        let mut tool = Command::new(&self.tool);
        tool.arg(&self.sdk).arg("-o").arg(&file).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        let mut child = crate::child::spawn(&mut tool).ok()?;
        let deadline = Instant::now() + Duration::from_secs(10);
        let active = |ms| Instant::now() < deadline && cancel.recv_timeout(Duration::from_millis(ms)) == Err(RecvTimeoutError::Timeout);
        loop {
            match child.try_wait() {
                Ok(Some(status)) if status.success() => break,
                Ok(Some(_)) => return None,
                Ok(None) if active(8) => {}
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
        let data = self.out.join("Intermediates.noindex/XCBuildData");
        let directory = self.out.join("SDKStatCaches.noindex");
        while active(4) && !directory.exists() {
            if let Ok(entries) = fs::read_dir(&data) {
                for entry in entries.take(8).flatten() {
                    let path = entry.path();
                    if path.extension().is_some_and(|s| s == "xcbuilddata")
                        && let Some(manifest) = read_manifest(&path.join("manifest.json"))
                    {
                        return self.publish(&manifest, &file);
                    }
                }
            }
        }
        None
    }

    fn publish(&self, manifest: &serde_json::Value, file: &Path) -> Option<()> {
        let directory = self.out.join("SDKStatCaches.noindex");
        let commands = manifest["commands"].as_object()?;
        let dest = commands.values().find_map(|task| {
            let [program, sdk, option, output] = task["args"].as_array()?.as_slice() else { return None };
            if task["tool"] != "shell" || Path::new(sdk.as_str()?) != self.sdk || option != "-o" {
                return None;
            }
            let program = Path::new(program.as_str()?);
            if program != self.tool && (Some(program) != self.alias.as_deref() || fs::read_link(program).ok()? != self.tool) {
                return None;
            }
            let path = Path::new(output.as_str()?);
            (path.parent()? == directory && valid_name(path.file_name()?.to_str()?)).then_some(path)
        })?;
        // A second builder can start after plan(). Only seed a directory
        // we created. Pin both directories so a concurrent rename cannot
        // redirect the link, and never replace a file Swift has opened.
        let out = fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW_ANY | libc::O_DIRECTORY).open(&self.out).ok()?;
        let cache = c"SDKStatCaches.noindex";
        let from = CString::new(file.as_os_str().as_bytes()).ok()?;
        let name = CString::new(dest.file_name()?.as_bytes()).ok()?;
        // SAFETY: all paths are live C strings. out owns its descriptor,
        // and a successful openat returns a new descriptor owned here.
        unsafe {
            if libc::mkdirat(out.as_raw_fd(), cache.as_ptr(), 0o755) != 0 {
                return None;
            }
            let fd = libc::openat(out.as_raw_fd(), cache.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
            if fd < 0 {
                return None;
            }
            let dir = OwnedFd::from_raw_fd(fd);
            (libc::linkat(libc::AT_FDCWD, from.as_ptr(), dir.as_raw_fd(), name.as_ptr(), 0) == 0).then_some(())
        }
    }
}

fn valid_name(name: &str) -> bool {
    let Some((sdk, key)) = name.strip_prefix("macosx").and_then(|s| s.strip_suffix(".sdkstatcache")).and_then(|s| s.rsplit_once('-')) else {
        return false;
    };
    sdk.contains('-')
        && sdk.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'))
        && key.len() == 64
        && key.bytes().all(|b| b.is_ascii_hexdigit())
}

fn read_manifest(path: &Path) -> Option<serde_json::Value> {
    const LIMIT: u64 = 8 << 20;
    let file = fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW_ANY | libc::O_NONBLOCK).open(path).ok()?;
    let info = file.metadata().ok()?;
    if !info.is_file() || info.len() > LIMIT {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > LIMIT {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::os::unix::fs::symlink;

    fn fixture() -> (PrivateDir, Cache, PathBuf, PathBuf) {
        let temp = PrivateDir::new("test-sdk-cache").unwrap();
        let root = temp.path().canonicalize().unwrap();
        let out = root.join("out");
        fs::create_dir(&out).unwrap();
        let file = root.join("from");
        fs::write(&file, "first").unwrap();
        let name = format!("macosx27.3-26C57-{}.sdkstatcache", "a".repeat(64));
        let path = out.join("SDKStatCaches.noindex").join(name);
        let plan = Cache { alias: None, tool: "/tools/clang-stat-cache".into(), sdk: "/SDKs/MacOSX27.3.sdk".into(), out };
        (temp, plan, file, path)
    }

    fn task(plan: &Cache, dest: &Path) -> serde_json::Value {
        json!({"commands":{"cache":{"tool":"shell","args":[plan.tool,plan.sdk,"-o",dest]}}})
    }

    #[test]
    fn only_a_matching_task_and_a_new_cache_directory_can_receive_a_file() {
        let (_temp, plan, file, path) = fixture();
        let manifest = task(&plan, &path);
        for (index, replacement) in [(0, "other-tool"), (1, "other-sdk"), (2, "--output")] {
            let mut other = manifest.clone();
            other["commands"]["cache"]["args"][index] = replacement.into();
            assert!(plan.publish(&other, &file).is_none());
        }
        let mut other = manifest.clone();
        other["commands"]["cache"]["tool"] = "phony".into();
        assert!(plan.publish(&other, &file).is_none());
        for foreign in [
            path.with_file_name("other"),
            path.with_file_name("macosx27.3-26C57-short.sdkstatcache"),
            plan.out.join(path.file_name().unwrap()),
            path.with_file_name("..").join(path.file_name().unwrap()),
        ] {
            assert!(plan.publish(&task(&plan, &foreign), &file).is_none());
        }
        assert!(!path.parent().unwrap().exists());
        plan.publish(&manifest, &file).unwrap();
        fs::remove_file(&file).unwrap();
        fs::write(&file, "second").unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        assert_eq!(fs::read(&path).unwrap(), b"first");
        fs::remove_file(&path).unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        assert!(!path.exists());
    }

    #[test]
    fn only_the_planned_symlink_to_the_selected_cache_tool_is_accepted() {
        let (temp, mut plan, file, path) = fixture();
        let alias = temp.path().join("tool");
        let mut manifest = task(&plan, &path);
        manifest["commands"]["cache"]["args"][0] = json!(alias);
        symlink(&plan.tool, &alias).unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        plan.alias = Some(alias.clone());
        fs::remove_file(&alias).unwrap();
        symlink("other", &alias).unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        fs::remove_file(&alias).unwrap();
        symlink(&plan.tool, &alias).unwrap();
        plan.publish(&manifest, &file).unwrap();
        assert_eq!(fs::read(path).unwrap(), b"first");
    }

    #[test]
    fn redirected_output_and_manifest_paths_are_ignored() {
        let (temp, plan, file, path) = fixture();
        let root = temp.path().canonicalize().unwrap();
        let manifest = task(&plan, &path);
        let other = root.join("other");
        fs::create_dir(&other).unwrap();
        symlink(&other, path.parent().unwrap()).unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        fs::remove_file(path.parent().unwrap()).unwrap();
        fs::remove_dir(&plan.out).unwrap();
        symlink(&other, &plan.out).unwrap();
        assert!(plan.publish(&manifest, &file).is_none());
        assert_eq!(fs::read_dir(&other).unwrap().count(), 0);
        let data = other.join("manifest.json");
        fs::write(&data, manifest.to_string()).unwrap();
        assert_eq!(read_manifest(&data), Some(manifest));
        assert!(read_manifest(&plan.out.join("manifest.json")).is_none());
        let link = root.join("linked.json");
        symlink(&data, &link).unwrap();
        assert!(read_manifest(&link).is_none());
        assert!(read_manifest(&other).is_none());
        fs::OpenOptions::new().write(true).open(&data).unwrap().set_len((8 << 20) + 1).unwrap();
        assert!(read_manifest(&data).is_none());
    }
}
