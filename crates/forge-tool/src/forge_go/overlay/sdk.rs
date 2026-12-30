//! Toolchain packages are relocatable. Identify the selected installation
//! by its Go release, host tools and overlay inputs, never a project path.
//! The publisher and installation directory must be trusted, as for GOROOT.
//! Checksums detect corruption, they do not authenticate a publisher.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use super::driver;
use super::{COMPILE, Compiler, GoEnv, PrivateDir, Purpose, resolve};
use crate::forge_go::{SDK_ENV, checked_digest, parse_hex32};
use crate::{sha256, store};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const MANIFEST: &str = "compiler.id";
const FORMAT: u32 = 1;
const MAX_MANIFEST: u64 = 8192;
const MAX_BINARY: u64 = 512 << 20;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    format: u32,
    platform: String,
    overlay: String,
    goroot: BTreeMap<String, String>,
    sha256: String,
    blake3: String,
    size: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    driver: Option<Driver>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Driver {
    recipe: String,
    asm_sha256: String,
    asm_size: u64,
    link_sha256: String,
    link_size: u64,
    sha256: String,
    size: u64,
}

fn platform(go: &GoEnv) -> Option<String> {
    if !matches!(go.hostos.as_str(), "darwin" | "linux")
        || !matches!(go.hostarch.as_str(), "arm64" | "amd64")
        || !go.version.starts_with("go1.")
        || !go.version.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'.')
    {
        return None;
    }
    Some(format!("{}-{}-{}", go.version, go.hostos, go.hostarch))
}

// The executable that launches cmd/compile, all Go tools that take part
// in the native build and the distribution defaults. The separate overlay
// key includes every patched file, insertion, ABI rule and added source.
fn tools(go: &GoEnv) -> [String; 6] {
    let dir = format!("pkg/tool/{}_{}", go.hostos, go.hostarch);
    ["VERSION".into(), "go.env".into(), "bin/go".into(), format!("{dir}/compile"), format!("{dir}/asm"), format!("{dir}/link")]
}

fn sha(path: &Path) -> io::Result<String> {
    let mut file = store::open_regular(path)?;
    let len = file.metadata()?.len();
    if len == 0 || len > MAX_BINARY {
        return Err(io::Error::other("invalid tool size"));
    }
    let mut h = sha256::Sha256::new();
    let mut buf = vec![0; 128 << 10];
    let mut read = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        read += n as u64;
        if read > len {
            return Err(io::Error::other("tool grew while hashing"));
        }
        h.update(&buf[..n]);
    }
    if read != len {
        return Err(io::Error::other("tool truncated while hashing"));
    }
    Ok(sha256::hex(&h.finish()))
}

pub(super) fn fingerprint(go: &GoEnv) -> io::Result<BTreeMap<String, String>> {
    tools(go).into_iter().map(|name| Ok((name.clone(), sha(&go.goroot.join(&name))?))).collect()
}

fn manifest(env: &GoEnv, compiler: &Compiler, goroot: BTreeMap<String, String>) -> Result<Package, String> {
    let platform = platform(env).ok_or("unsupported Go host")?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let source = compiler.path.with_file_name(driver::NAME);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let driver = if source.try_exists().map_err(|e| e.to_string())? {
        let link = source.with_file_name(driver::LINK);
        let asm = source.with_file_name(driver::ASM);
        Some(Driver {
            asm_sha256: sha(&asm).map_err(|e| e.to_string())?,
            asm_size: fs::metadata(&asm).map_err(|e| e.to_string())?.len(),
            link_sha256: sha(&link).map_err(|e| e.to_string())?,
            link_size: fs::metadata(&link).map_err(|e| e.to_string())?.len(),
            recipe: driver::recipe(env).ok_or("cmd/go changed during installation")?,
            sha256: sha(&source).map_err(|e| e.to_string())?,
            size: fs::metadata(&source).map_err(|e| e.to_string())?.len(),
        })
    } else {
        None
    };
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let driver = None;
    Ok(Package {
        driver,
        format: FORMAT,
        platform,
        overlay: compiler.key.clone(),
        goroot,
        sha256: sha(&compiler.path).map_err(|e| e.to_string())?,
        blake3: compiler.digest.clone(),
        size: fs::metadata(&compiler.path).map_err(|e| e.to_string())?.len(),
    })
}

impl Package {
    fn encode(&self) -> Result<Vec<u8>, String> {
        let mut record = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        record.push(b'\n');
        Ok(record)
    }
}

// A locally built driver has the same integrity requirements as an
// installed one. Its overlay key additionally binds it to this GOROOT.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) fn record_local(go: &GoEnv, dir: &Path, key: &str, before: BTreeMap<String, String>) -> Result<(), String> {
    if fingerprint(go).ok().as_ref() != Some(&before) {
        return Err("GOROOT changed during the local build".into());
    }
    let compiler = super::ready(dir, key).ok_or("missing local compiler")?;
    let record = manifest(go, &compiler, before)?.encode()?;
    fs::write(dir.join(MANIFEST), record).map_err(|e| e.to_string())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) fn local(go: &GoEnv, dir: &Path, key: &str) -> Option<Compiler> {
    let compiler = load(dir, go, key, &dir.join("verified"), None)?;
    Some(Compiler { installed: false, ..compiler })
}

// Go creates executables subject to the caller's umask. The SDK loader
// rejects group-writable tools, so publish them with owner-only access.
fn publish_tool(source: &Path, destination: &Path) -> io::Result<()> {
    #[cfg(unix)]
    fs::set_permissions(source, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    fs::rename(source, destination)
}

pub(in crate::forge_go) fn install_compiler(dir: &Path) -> Result<(), String> {
    let dir = std::path::absolute(dir).map_err(|e| e.to_string())?;
    if dir.try_exists().map_err(|e| e.to_string())? {
        return Err(format!("{} already exists", dir.display()));
    }
    let env = GoEnv::query(None)?;
    if let Some(why) = env.unsupported() {
        return Err(why);
    }
    platform(&env).ok_or("unsupported Go host")?;
    let goroot = fingerprint(&env).map_err(|e| format!("cannot identify GOROOT: {e}"))?;
    let parent = dir.parent().ok_or("missing installation parent")?;
    let tmp = PrivateDir::new_in(parent, "go-toolchain").map_err(|e| format!("{}: {e}", parent.display()))?;
    let compiler = resolve(&env, tmp.path(), Purpose::Install)?;
    if fingerprint(&env).ok().as_ref() != Some(&goroot) {
        return Err("GOROOT changed during installation".into());
    }
    let package = manifest(&env, &compiler, goroot)?;
    let record = package.encode()?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let source = compiler.path.with_file_name(driver::NAME);
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut create = fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut create, 0o700);
    // Never replace a directory, even if it appeared during the build.
    create.create(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let binary = dir.join(COMPILE);
    let manifest = dir.join(MANIFEST);
    let publish = || -> io::Result<()> {
        publish_tool(&compiler.path, &binary)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if package.driver.is_some() {
            publish_tool(&source, &dir.join(driver::NAME))?;
            publish_tool(&source.with_file_name(driver::ASM), &dir.join(driver::ASM))?;
            publish_tool(&source.with_file_name(driver::LINK), &dir.join(driver::LINK))?;
        }
        // The loader rejects group-writable manifests, even under umask 0002.
        store::create_private_file(&manifest)?.write_all(&record)
    };
    if let Err(e) = publish() {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let _ = fs::remove_file(dir.join(driver::NAME));
            let _ = fs::remove_file(dir.join(driver::ASM));
            let _ = fs::remove_file(dir.join(driver::LINK));
        }
        let _ = fs::remove_file(&manifest);
        let _ = fs::remove_file(&binary);
        let _ = fs::remove_dir(&dir);
        return Err(format!("{}: {e}", dir.display()));
    }
    eprintln!("forge go: installed compiler for {} in {}", env.version, dir.display());
    Ok(())
}

#[cfg(unix)]
fn trusted(md: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: geteuid has no arguments or preconditions.
    md.mode() & 0o022 == 0 && (md.uid() == 0 || md.uid() == unsafe { libc::geteuid() })
}

#[cfg(not(unix))]
fn trusted(_: &fs::Metadata) -> bool {
    false
}

fn directory(path: &Path) -> bool {
    path.is_absolute() && fs::symlink_metadata(path).is_ok_and(|md| md.is_dir() && trusted(&md))
}

// A tool needs its distribution checksum, not a second BLAKE3 pass.
// Reuse that checksum only for an identical, settled file (device, inode,
// size, nanosecond mtime and ctime). Keep records outside the installation.
fn checked_sha(path: &Path, record: &Path, expected: &str) -> Option<store::FileIdentity> {
    let now = std::time::SystemTime::now();
    let md = fs::symlink_metadata(path).ok()?;
    if !md.is_file() || md.len() == 0 || md.len() > MAX_BINARY || !store::valid_blob_id(expected) {
        return None;
    }
    let id = store::FileIdentity::from_path_with_metadata(path, &md)?;
    let settled = id.settled(now);
    let stamp = format!("{}\t{expected}\n", id.stamp_string());
    if settled && fs::read_to_string(record).is_ok_and(|text| text == stamp) {
        return Some(id);
    }
    if sha(path).ok()? != expected || store::FileIdentity::from_path_with_metadata(path, &fs::symlink_metadata(path).ok()?) != Some(id) {
        return None;
    }
    if settled {
        let _ = crate::ir_front_end::write_object(record, stamp.as_bytes());
    }
    Some(id)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn auxiliary(path: &Path, check: &Path, expected: &str, size: u64) -> Option<store::FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let md = fs::symlink_metadata(path).ok()?;
    if !md.is_file() || !trusted(&md) || md.mode() & 0o111 == 0 || md.len() != size {
        return None;
    }
    let id = store::FileIdentity::from_path_with_metadata(path, &md)?;
    (checked_sha(path, check, expected)? == id).then_some(id)
}

fn load(dir: &Path, go: &GoEnv, key: &str, check: &Path, forge: Option<&Path>) -> Option<Compiler> {
    if !directory(dir) {
        return None;
    }
    let manifest = store::open_regular(&dir.join(MANIFEST)).ok()?;
    let md = manifest.metadata().ok()?;
    if md.len() > MAX_MANIFEST || !trusted(&md) {
        return None;
    }
    let mut text = Vec::new();
    manifest.take(MAX_MANIFEST + 1).read_to_end(&mut text).ok()?;
    if text.len() as u64 != md.len() {
        return None;
    }
    let package: Package = serde_json::from_slice(&text).ok()?;
    if package.format != FORMAT || package.platform != platform(go)? || package.overlay != key || package.goroot.len() != tools(go).len() {
        return None;
    }
    let path = dir.join(COMPILE);
    let md = fs::symlink_metadata(&path).ok()?;
    if !md.is_file() || !trusted(&md) || md.len() != package.size || !store::valid_blob_id(&package.blake3) {
        return None;
    }
    #[cfg(unix)]
    if std::os::unix::fs::MetadataExt::mode(&md) & 0o111 == 0 {
        return None;
    }
    let id = store::FileIdentity::from_path_with_metadata(&path, &md)?;
    let expected = parse_hex32(&package.sha256)?;
    store::create_private_dir_all(check).ok()?;
    let verify_tools = || {
        for (i, name) in tools(go).iter().enumerate() {
            checked_sha(&go.goroot.join(name), &check.join(format!("tool-{i}.checked")), package.goroot.get(name)?)?;
        }
        Some(())
    };
    let receipt = check.join("installed.checked");
    let verify_package = || {
        let digest = checked_digest(&path, &receipt, Some(&expected)).ok()?;
        if digest != package.blake3 || store::FileIdentity::from_path_with_metadata(&path, &fs::symlink_metadata(&path).ok()?) != Some(id) {
            return None;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let extra = if let Some(record) = &package.driver {
            if driver::recipe(go)? != record.recipe {
                return None;
            }
            let driver = auxiliary(&dir.join(driver::NAME), &check.join("driver.checked"), &record.sha256, record.size)?;
            let linker = auxiliary(&dir.join(driver::LINK), &check.join("linker.checked"), &record.link_sha256, record.link_size)?;
            let assembler = auxiliary(&dir.join(driver::ASM), &check.join("assembler.checked"), &record.asm_sha256, record.asm_size)?;
            Some((record, driver::Tools { compiler: id, driver, linker, assembler }))
        } else {
            None
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let extra = ();
        Some((digest, extra))
    };
    // Balance the SDK and GOROOT reads across two threads only on a
    // cold start. Publish the driver's identity after both have succeeded.
    let (digest, extra) = if receipt.is_file() {
        verify_tools()?;
        verify_package()?
    } else {
        std::thread::scope(|scope| {
            let tools_and_helper = || {
                verify_tools()?;
                // While the other thread reads the SDK, prime the cache
                // for the next input of the codegen marker. The caller
                // still checks the executable's identity before using it.
                if let (Some(exe), Some(home)) = (forge, check.parent()) {
                    let _ = super::exe_digest(exe, home);
                }
                Some(())
            };
            let Ok(task) = std::thread::Builder::new().spawn_scoped(scope, tools_and_helper) else {
                verify_tools()?;
                return verify_package();
            };
            let result = verify_package();
            task.join().ok()??;
            result
        })?
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let key = if let Some((record, tools)) = extra {
        driver::register(go, &path, tools);
        let mut h = crate::hash::Hasher::derive_key("forge installed Go tools");
        for field in [key, &record.recipe, &record.sha256, &record.link_sha256, &record.asm_sha256] {
            h.field(field);
        }
        h.hex()
    } else {
        key.to_owned()
    };
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let key = {
        let () = extra;
        key.to_owned()
    };
    Some(Compiler { path, key, digest, built: None, bootstrap: None, installed: true })
}

fn roots(exe: Option<PathBuf>, cache: Option<PathBuf>, home: Option<PathBuf>) -> impl Iterator<Item = PathBuf> {
    let bin = exe.and_then(|path| Some(path.parent()?.join("go-toolchains")));
    let xdg = cache.filter(|p| p.is_absolute()).map(|p| p.join("forge/go-toolchains"));
    let user = home.filter(|p| p.is_absolute()).map(|p| p.join(".cache/forge/go-toolchains"));
    [bin, xdg, user].into_iter().flatten().filter(|p| p.is_absolute())
}

pub(super) fn discover(go: &GoEnv, key: &str, check: &Path) -> Option<Compiler> {
    let name = platform(go)?;
    let forge = env::current_exe().ok();
    let find = |root: &Path| directory(root).then(|| load(&root.join(&name), go, key, check, forge.as_deref())).flatten();
    if let Some(path) = env::var_os(SDK_ENV).filter(|v| !v.is_empty()).map(PathBuf::from) {
        let found = load(&path, go, key, check, forge.as_deref()).or_else(|| find(&path));
        if found.is_none() {
            eprintln!("forge go: no matching installed compiler in {}, using the local overlay", path.display());
        }
        return found;
    }
    let var = |k| env::var_os(k).map(PathBuf::from);
    roots(forge.clone(), var("XDG_CACHE_HOME"), var("HOME")).find_map(|dir| find(&dir))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn fixture(root: &Path) -> GoEnv {
        GoEnv {
            goroot: root.into(),
            version: "go1.27.5".into(),
            goos: "darwin".into(),
            goarch: "arm64".into(),
            hostos: "darwin".into(),
            hostarch: "arm64".into(),
            experiment: String::new(),
        }
    }

    #[test]
    fn only_known_host_platforms_and_absolute_roots() {
        let mut go = fixture(Path::new("/sdk/go"));
        assert_eq!(platform(&go).as_deref(), Some("go1.27.5-darwin-arm64"));
        go.hostos = "linux".into();
        go.hostarch = "amd64".into();
        assert_eq!(platform(&go).as_deref(), Some("go1.27.5-linux-amd64"));
        go.hostarch = "arm64".into();
        assert_eq!(platform(&go).as_deref(), Some("go1.27.5-linux-arm64"));
        go.version.push_str("/../bad");
        assert!(platform(&go).is_none());
        let search = |cache: &str| roots(Some("/bin/forge".into()), Some(cache.into()), Some("/accounts/name".into())).collect::<Vec<_>>();
        assert_eq!(search("relative"), [Path::new("/bin/go-toolchains"), Path::new("/accounts/name/.cache/forge/go-toolchains")]);
        assert_eq!(search("/cache")[1], Path::new("/cache/forge/go-toolchains"));
    }

    #[test]
    fn installed_compiler_is_bound_to_sources_tools_platform_and_both_checksums() {
        let tmp = PrivateDir::new("go-toolchain").unwrap();
        let dir = tmp.path().join("sdk");
        store::create_private_dir_all(&dir).unwrap();
        let bin = dir.join(COMPILE);
        let record = dir.join(MANIFEST);
        let check = tmp.path().join("checked");
        let go = fixture(&tmp.path().join("go"));
        for tool in tools(&go) {
            let path = go.goroot.join(&tool);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, &tool).unwrap();
        }
        let built = tmp.path().join("built");
        fs::write(&built, "first").unwrap();
        fs::set_permissions(&built, fs::Permissions::from_mode(0o775)).unwrap();
        publish_tool(&built, &bin).unwrap();
        let mode = |mode| fs::set_permissions(&bin, fs::Permissions::from_mode(mode)).unwrap();
        let stat = fs::metadata(&bin).unwrap();
        let package = Package {
            format: FORMAT,
            platform: platform(&go).unwrap(),
            overlay: "a".into(),
            goroot: fingerprint(&go).unwrap(),
            sha256: sha(&bin).unwrap(),
            blake3: blake3::hash(b"first").to_hex().to_string(),
            size: 5,
            driver: None,
        };
        let get = |key| load(&dir, &go, key, &check, None);
        assert!(get("a").is_none());
        let valid = serde_json::to_string(&package).unwrap();
        store::create_private_file(&record).unwrap().write_all(valid.as_bytes()).unwrap();
        assert!(get("a").unwrap().installed);
        assert!(get("b").is_none());
        for corrupt in [
            valid.replace("go1.27.5", "go1.27.6"),
            valid.replace("darwin-arm64", "linux-arm64"),
            valid.replace(&package.sha256, &"0".repeat(64)),
            valid.replace(&package.blake3, &"0".repeat(64)),
            format!("{valid}\njunk"),
            format!("{valid}{}", " ".repeat(MAX_MANIFEST as usize)),
        ] {
            fs::write(&record, corrupt).unwrap();
            assert!(get("a").is_none());
        }
        fs::write(&record, &valid).unwrap();
        for tool in tools(&go) {
            let path = go.goroot.join(&tool);
            let before = fs::metadata(&path).unwrap().modified().unwrap();
            fs::write(&path, "x".repeat(tool.len())).unwrap();
            fs::File::open(&path).unwrap().set_modified(before).unwrap();
            assert!(get("a").is_none(), "{tool}");
            fs::write(&path, &tool).unwrap();
            assert!(get("a").is_some());
        }
        fs::write(&bin, "other").unwrap();
        fs::File::open(&bin).unwrap().set_modified(stat.modified().unwrap()).unwrap();
        assert!(get("a").is_none());
        fs::write(&bin, "first").unwrap();
        assert!(get("a").is_some());
        for insecure in [0o644, 0o777] {
            mode(insecure);
            assert!(get("a").is_none());
        }
        mode(0o755);
        for path in [&bin, &record] {
            let moved = path.with_extension("moved");
            fs::rename(path, &moved).unwrap();
            symlink(&moved, path).unwrap();
            assert!(get("a").is_none());
            fs::remove_file(path).unwrap();
            fs::rename(moved, path).unwrap();
        }
        let link = tmp.path().join("link");
        symlink(&dir, &link).unwrap();
        assert!(load(&link, &go, "a", &check, None).is_none());
    }
}
