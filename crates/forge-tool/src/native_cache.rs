//! Intercept compiler names on Cargo's PATH via ccache or the built-in object cache (`native_objects.rs`).

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, symlink};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use crate::binfmt::{BinaryFormat, parse_dynamic_deps};
use crate::hash::Hasher;
use crate::native_objects;

const DRIVERS: &[&str] = &["cc", "c++", "clang", "clang++", "gcc", "g++"];
const CHECK: &str = "forge-ccache-compiler-check";
const CHECK_COMMAND: &str = "forge-ccache-compiler-check %compiler%";
const WRAPPERS: &str = "__FORGE_NATIVE_WRAPPERS";
pub(super) const WRAPPER_DIR: &str = "native-wrappers";
pub(super) const TOOL_ENV: [&[&str]; 2] = [crate::wrapper::APPLE_TOOL_ENV, &["TOOLCHAINS", "DRIVERKIT_DEPLOYMENT_TARGET"]];
const XCODE_DEVELOPER: &str = "__FORGE_NATIVE_DEVELOPER_DIR";
const XCODE_SDK: &str = "__FORGE_NATIVE_SDKROOT";
const RESPECTS_CACHE_FILE: &str = "ccache-respects";
const MAX_RESPECTS_ENTRIES: usize = 16;
const BINARY_HASH_CACHE_FILE: &str = "native-binary-hashes";
const MAX_BINARY_HASH_ENTRIES: usize = 64;
const BINARY_HASH_BUF_SIZE: usize = 64 * 1024;
const MAX_TOOLCHAIN_SHARED_LIBS: usize = 32;

pub(super) fn find(path: &[PathBuf], name: &OsStr) -> Option<PathBuf> {
    path.iter()
        .map(|dir| dir.join(name))
        .find(|file| fs::metadata(file).is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0))
        .and_then(|file| std::path::absolute(file).ok())
}

pub(super) fn configure(cmd: &mut Command, path: OsString, no_store: bool) -> Option<PathBuf> {
    let inherited = std::env::var_os(WRAPPERS);
    let enabled = !no_store && std::env::var_os("FORGE_NATIVE_CACHE").as_deref() != Some(OsStr::new("0"));
    cmd.env_remove(XCODE_DEVELOPER).env_remove(XCODE_SDK).env_remove(native_objects::STORE);
    if !enabled && inherited.is_none() {
        cmd.env("PATH", path);
        return None;
    }
    let dirs: Vec<_> = std::env::split_paths(&path).filter(|d| Some(d.as_os_str()) != inherited.as_deref()).collect();
    let path = if inherited.is_some() {
        cmd.env_remove(WRAPPERS);
        if std::env::var_os("CCACHE_COMPILERCHECK").as_deref() == Some(OsStr::new(CHECK_COMMAND)) {
            cmd.env_remove("CCACHE_COMPILERCHECK").env_remove("CCACHE_NODIRECT");
        }
        std::env::join_paths(&dirs).unwrap_or(path)
    } else {
        path
    };
    let cache = find(&dirs, OsStr::new("ccache"));
    if enabled && (cache.is_none() || std::env::var_os("FORGE_NATIVE_CACHE").as_deref() == Some(OsStr::new("1"))) {
        if let Ok(executable) = std::env::current_exe()
            && let Ok(root) = std::path::absolute(native_objects::default_root())
            && let Some(wrappers) = make_wrappers(&dirs, &executable)
            && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
        {
            cmd.env(WRAPPERS, wrappers).env("PATH", path).env(native_objects::STORE, &root);
            return Some(root);
        }
    } else if enabled
        && let Some(cache) = cache
        && respects_path(&cache, &path)
        && let Some(wrappers) = make_wrappers(&dirs, &cache)
        && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
    {
        // Preprocess on hits so newly appearing headers invalidate; compilercheck
        // identifies the Xcode compiler without bypassing /usr/bin/cc's SDK selection.
        cmd.env(WRAPPERS, wrappers)
            .env("PATH", path)
            .env("CCACHE_NODIRECT", "1")
            .env_remove("CCACHE_DIRECT")
            .env("CCACHE_COMPILERCHECK", CHECK_COMMAND);
        if let Some((developer, sdk)) = pinned_xcode() {
            cmd.env(XCODE_DEVELOPER, developer).env(XCODE_SDK, sdk);
        }
        return None;
    }
    cmd.env("PATH", path);
    None
}

pub(super) fn hash_metadata(hash: &mut Hasher, md: &fs::Metadata) {
    for v in [md.dev(), md.ino(), md.size(), md.mtime() as u64, md.mtime_nsec() as u64, md.ctime() as u64, md.ctime_nsec() as u64] {
        hash.field(v.to_le_bytes());
    }
}

fn kv_cache_get(file: &Path, key: &str, valid: impl Fn(&str) -> bool) -> Option<String> {
    fs::read_to_string(file).ok()?.lines().find_map(|line| {
        let (k, v) = line.split_once('\t')?;
        (k == key && valid(v)).then(|| v.to_string())
    })
}

fn kv_cache_put(file: &Path, key: &str, value: &str, max: usize, valid: impl Fn(&str) -> bool) {
    let mut entries = Vec::with_capacity(max);
    entries.push(format!("{key}\t{value}"));
    if let Ok(existing) = fs::read_to_string(file) {
        for line in existing.lines() {
            if entries.len() >= max {
                break;
            }
            if let Some((k, v)) = line.split_once('\t') && k != key && valid(v) {
                entries.push(format!("{k}\t{v}"));
            }
        }
    }
    let _ = crate::store::write_private_file_atomic(file, format!("{}\n", entries.join("\n")).as_bytes());
}

fn respects_path_cache_key(cache: &Path, path: &OsStr) -> Option<String> {
    let canon = cache.canonicalize().ok()?;
    let md = fs::metadata(&canon).ok()?;
    let mut hash = Hasher::derive_key("forge store v2 ccache respects path");
    hash.field(canon.as_os_str().as_encoded_bytes());
    hash_metadata(&mut hash, &md);
    hash.field(path.as_encoded_bytes());
    let mut env_vars: Vec<(OsString, OsString)> = std::env::vars_os()
        .filter(|(k, _)| k.to_str().is_some_and(|n| n.starts_with("CCACHE_") || matches!(n, "HOME" | "XDG_CONFIG_HOME")))
        .collect();
    env_vars.sort_unstable();
    for (k, v) in &env_vars {
        hash.field(k.as_encoded_bytes());
        hash.field(v.as_encoded_bytes());
    }
    let mut config_paths: Vec<PathBuf> = [
        ("CCACHE_CONFIGPATH", ""),
        ("CCACHE_DIR", "ccache.conf"),
        ("XDG_CONFIG_HOME", "ccache/ccache.conf"),
    ]
    .into_iter()
    .filter_map(|(var, rel)| {
        let p = PathBuf::from(std::env::var_os(var)?);
        Some(if rel.is_empty() { p } else { p.join(rel) })
    })
    .collect();
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        config_paths.extend([
            home.join(".config/ccache/ccache.conf"),
            home.join("Library/Preferences/ccache/ccache.conf"),
            home.join(".ccache/ccache.conf"),
        ]);
    }
    config_paths.push(PathBuf::from("/etc/ccache.conf"));
    if let Some(prefix) = canon.parent().and_then(Path::parent) {
        config_paths.push(prefix.join("etc/ccache.conf"));
    }
    for cfg in config_paths {
        hash.field(cfg.as_os_str().as_encoded_bytes());
        match fs::metadata(&cfg) {
            Ok(md) => {
                hash.field("file");
                hash_metadata(&mut hash, &md);
            }
            Err(_) => hash.field("absent"),
        }
    }
    Some(hash.hex())
}

pub(super) fn binary_content_hash(path: &Path, file: &mut fs::File) -> Option<String> {
    binary_content_hash_in(path, file, &crate::store::forge_home().join("cache"), SystemTime::now())
}

fn binary_content_hash_in(path: &Path, file: &mut fs::File, cache_dir: &Path, started: SystemTime) -> Option<String> {
    let md = file.metadata().ok()?;
    if !md.is_file() {
        return None;
    }
    let before = crate::store::FileIdentity::from_metadata(&md)?;
    let settled = before.settled(started);
    let mut key_h = Hasher::derive_key("forge store v2 native binary hash memo");
    key_h.field(path.as_os_str().as_encoded_bytes());
    hash_metadata(&mut key_h, &md);
    let memo_key = key_h.hex();
    let cache_file = cache_dir.join(BINARY_HASH_CACHE_FILE);
    if settled && let Some(v) = kv_cache_get(&cache_file, &memo_key, crate::store::valid_blob_id) {
        return Some(v);
    }

    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; BINARY_HASH_BUF_SIZE];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    if crate::store::FileIdentity::from_file(file)? != before {
        return None;
    }
    let digest = hasher.finalize().to_hex().to_string();
    if settled {
        kv_cache_put(&cache_file, &memo_key, &digest, MAX_BINARY_HASH_ENTRIES, crate::store::valid_blob_id);
    }
    Some(digest)
}

fn is_file(p: &Path) -> bool {
    fs::metadata(p).is_ok_and(|m| m.is_file())
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir if out.pop() => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_compiler_backend_lib(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["libllvm", "libclang", "liblto", "libmlir", "libpolly", "libbfd", "libopcodes"]
        .iter()
        .any(|p| lower.starts_with(p))
}

fn is_system_lib_dir(dir: &Path) -> bool {
    let norm = fs::canonicalize(dir).unwrap_or_else(|_| lexical_normalize(dir));
    crate::util::is_system_lib_path(&norm, true)
}

fn expand_elf_rpath_entry(raw: &str, origin: &Path) -> Vec<PathBuf> {
    if raw.is_empty() {
        return Vec::new();
    }
    let origin_str = origin.to_string_lossy();
    let base = raw.replace("${ORIGIN}", &origin_str).replace("$ORIGIN", &origin_str);
    if base.contains("${LIB}") || base.contains("$LIB") {
        ["lib64", "lib"]
            .into_iter()
            .map(|lib| PathBuf::from(base.replace("${LIB}", lib).replace("$LIB", lib)))
            .collect()
    } else {
        vec![PathBuf::from(base)]
    }
}

fn expand_macho_path(raw: &str, loader_dir: &Path, exec_dir: &Path) -> Option<PathBuf> {
    for (prefix, base) in [("@loader_path", loader_dir), ("@executable_path", exec_dir)] {
        if let Some(rest) = raw.strip_prefix(prefix) {
            return if rest.is_empty() { Some(base.to_path_buf()) } else { rest.strip_prefix('/').map(|r| base.join(r)) };
        }
    }
    Some(PathBuf::from(raw))
}

fn host_linux_multiarch() -> Option<&'static str> {
    if cfg!(target_arch = "x86_64") { Some("x86_64-linux-gnu") }
    else if cfg!(target_arch = "aarch64") { Some("aarch64-linux-gnu") }
    else if cfg!(target_arch = "riscv64") { Some("riscv64-linux-gnu") }
    else if cfg!(target_arch = "s390x") { Some("s390x-linux-gnu") }
    else if cfg!(target_arch = "arm") { Some("arm-linux-gnueabihf") }
    else if cfg!(target_arch = "x86") { Some("i386-linux-gnu") }
    else { None }
}

fn ld_so_conf_dirs() -> Vec<PathBuf> {
    fn collect_from(path: &Path, depth: u8, out: &mut Vec<PathBuf>) {
        if depth > 2 {
            return;
        }
        let Ok(text) = fs::read_to_string(path) else { return };
        let base_dir = path.parent().unwrap_or_else(|| Path::new("/etc"));
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(pat) = line.strip_prefix("include").and_then(|s| s.strip_prefix(char::is_whitespace)) {
                let pat = pat.trim();
                let full = if Path::new(pat).is_absolute() { PathBuf::from(pat) } else { base_dir.join(pat) };
                if let Some(file_pat) = full.file_name().and_then(|s| s.to_str())
                    && let Some((prefix, suffix)) = file_pat.split_once('*')
                    && let Some(parent) = full.parent()
                    && let Ok(entries) = fs::read_dir(parent)
                {
                    let mut matches: Vec<PathBuf> = entries
                        .filter_map(|e| Some(e.ok()?.path()))
                        .filter(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(suffix)))
                        .collect();
                    matches.sort();
                    for m in matches {
                        collect_from(&m, depth + 1, out);
                    }
                } else {
                    collect_from(&full, depth + 1, out);
                }
            } else if Path::new(line).is_absolute() {
                out.push(PathBuf::from(line));
            }
        }
    }
    let mut dirs = Vec::new();
    if cfg!(target_os = "linux") {
        collect_from(Path::new("/etc/ld.so.conf"), 0, &mut dirs);
    }
    dirs
}

fn is_under_non_system_prefix(path: &Path, root_prefix: Option<&Path>) -> bool {
    let Some(prefix) = root_prefix else { return false };
    !matches!(prefix.to_string_lossy().trim_end_matches('/'), "" | "/" | "/usr" | "/usr/local") && path.starts_with(prefix)
}

fn env_lib_paths(var: &str) -> Vec<PathBuf> {
    std::env::var_os(var)
        .map(|val| std::env::split_paths(&val).filter(|p| !p.as_os_str().is_empty()).collect())
        .unwrap_or_default()
}

fn push_prefix_lib_dirs(prefix: &Path, out: &mut Vec<PathBuf>) {
    out.push(prefix.join("lib"));
    out.push(prefix.join("lib64"));
    if let Some(multi) = host_linux_multiarch() {
        out.push(prefix.join("lib").join(multi));
    }
}

fn backend_prefix_dirs(cur: &Path, cur_prefix: Option<&Path>, root_prefix: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = vec![cur.to_path_buf()];
    if let Some(p) = cur_prefix {
        push_prefix_lib_dirs(p, &mut dirs);
    }
    if let Some(p) = root_prefix && Some(p) != cur_prefix {
        push_prefix_lib_dirs(p, &mut dirs);
    }
    dirs
}

/// Content-hash toolchain-local and compiler-backend shared libraries referenced by `binary`.
pub(super) fn toolchain_shared_lib_hashes(binary: &Path, file: &mut fs::File) -> Option<Vec<(PathBuf, String)>> {
    toolchain_shared_lib_hashes_in(binary, file, &crate::store::forge_home().join("cache"), SystemTime::now())
}

fn toolchain_shared_lib_hashes_in(
    root_binary: &Path,
    root_file: &mut fs::File,
    cache_dir: &Path,
    started: SystemTime,
) -> Option<Vec<(PathBuf, String)>> {
    let (Some(root_deps), Some(root_dir)) = (parse_dynamic_deps(root_file), root_binary.parent()) else {
        return Some(Vec::new());
    };
    let root_prefix = root_dir.parent();
    let mut visited = HashSet::from([root_binary.to_path_buf()]);
    let mut found_libs = BTreeMap::new();
    let inherited_rpaths: Vec<PathBuf> = match root_deps.format {
        BinaryFormat::Elf if root_deps.runpaths.is_empty() => {
            root_deps.rpaths.iter().flat_map(|r| expand_elf_rpath_entry(r, root_dir)).collect()
        }
        BinaryFormat::Elf => Vec::new(),
        BinaryFormat::MachO => root_deps.rpaths.iter().filter_map(|r| expand_macho_path(r, root_dir, root_dir)).collect(),
    };
    let ld_library_path = env_lib_paths("LD_LIBRARY_PATH");
    let dyld_library_path = env_lib_paths("DYLD_LIBRARY_PATH");
    let mut ld_conf_cache: Option<Vec<PathBuf>> = None;
    let mut queue = VecDeque::from([(root_binary.to_path_buf(), root_deps)]);

    while let Some((current_path, deps)) = queue.pop_front() {
        let Some(current_dir) = current_path.parent() else { continue };
        let current_prefix = current_dir.parent();

        for dep in &deps.needed {
            let basename = Path::new(&dep.name).file_name().and_then(|s| s.to_str()).unwrap_or(&dep.name);
            let is_backend = is_compiler_backend_lib(basename);

            let resolved_cand = match deps.format {
                BinaryFormat::Elf if dep.name.contains('/') => {
                    let cand = if Path::new(&dep.name).is_absolute() { PathBuf::from(&dep.name) } else { current_dir.join(&dep.name) };
                    (is_file(&cand) && (is_backend || !cand.parent().is_some_and(is_system_lib_dir))).then_some(cand)
                }
                BinaryFormat::Elf => {
                    // ELF search order: DT_RPATH (if no DT_RUNPATH), LD_LIBRARY_PATH, DT_RUNPATH, then fallback dirs for backend libs.
                    let mut dirs: Vec<(PathBuf, bool)> = Vec::new();
                    if deps.runpaths.is_empty() {
                        dirs.extend(deps.rpaths.iter().flat_map(|r| expand_elf_rpath_entry(r, current_dir)).map(|d| (d, true)));
                        dirs.extend(inherited_rpaths.iter().cloned().map(|d| (d, true)));
                    }
                    dirs.extend(ld_library_path.iter().cloned().map(|d| (d, false)));
                    dirs.extend(deps.runpaths.iter().flat_map(|r| expand_elf_rpath_entry(r, current_dir)).map(|d| (d, true)));
                    let mut hit = dirs
                        .iter()
                        .find_map(|(d, exp)| {
                            let c = d.join(&dep.name);
                            is_file(&c).then_some((c, d, *exp))
                        })
                        .and_then(|(c, d, exp)| (is_backend || (exp && !is_system_lib_dir(d))).then_some(c));
                    if hit.is_none() && is_backend {
                        let mut extra = backend_prefix_dirs(current_dir, current_prefix, root_prefix);
                        if let Some(m) = host_linux_multiarch() {
                            extra.extend([PathBuf::from("/usr/lib").join(m), PathBuf::from("/lib").join(m)]);
                        }
                        extra.extend(["/usr/lib64", "/usr/lib", "/lib64", "/lib"].map(PathBuf::from));
                        hit = extra.iter().map(|d| d.join(&dep.name)).find(|c| is_file(c)).or_else(|| {
                            ld_conf_cache.get_or_insert_with(ld_so_conf_dirs).iter().map(|d| d.join(&dep.name)).find(|c| is_file(c))
                        });
                    }
                    hit
                }
                BinaryFormat::MachO if dep.name.starts_with("@loader_path") || dep.name.starts_with("@executable_path") => {
                    expand_macho_path(&dep.name, current_dir, root_dir)
                        .filter(|c| is_file(c) && (is_backend || !c.parent().is_some_and(is_system_lib_dir)))
                }
                BinaryFormat::MachO if dep.name.starts_with("@rpath/") => {
                    let rel = &dep.name["@rpath/".len()..];
                    dyld_library_path
                        .iter()
                        .find_map(|d| {
                            let c = [d.join(rel), d.join(basename)].into_iter().find(|c| is_file(c))?;
                            (is_backend || !is_system_lib_dir(d)).then_some(c)
                        })
                        .or_else(|| {
                            deps.rpaths
                                .iter()
                                .filter_map(|r| expand_macho_path(r, current_dir, root_dir))
                                .chain(inherited_rpaths.iter().cloned())
                                .find_map(|d| {
                                    let c = d.join(rel);
                                    is_file(&c).then_some((c, d))
                                })
                                .and_then(|(c, d)| (is_backend || !is_system_lib_dir(&d)).then_some(c))
                        })
                        .or_else(|| {
                            is_backend
                                .then(|| {
                                    backend_prefix_dirs(current_dir, current_prefix, root_prefix)
                                        .into_iter()
                                        .map(|d| d.join(rel))
                                        .find(|c| is_file(c))
                                })
                                .flatten()
                        })
                }
                BinaryFormat::MachO if Path::new(&dep.name).is_absolute() => {
                    let cand = PathBuf::from(&dep.name);
                    is_backend
                        .then(|| dyld_library_path.iter().map(|d| d.join(basename)).find(|c| is_file(c)))
                        .flatten()
                        .or_else(|| {
                            (is_file(&cand)
                                && (is_backend
                                    || (!cand.parent().is_some_and(is_system_lib_dir)
                                        && is_under_non_system_prefix(&cand, root_prefix))))
                            .then_some(cand)
                        })
                }
                BinaryFormat::MachO => None,
            };

            let Some(cand) = resolved_cand else {
                // Fail closed if a required compiler backend library cannot be resolved.
                if is_backend && !dep.weak {
                    return None;
                }
                continue;
            };

            let canon = cand.canonicalize().ok()?;
            if !visited.insert(canon.clone()) {
                continue;
            }
            if found_libs.len() >= MAX_TOOLCHAIN_SHARED_LIBS {
                return None;
            }
            let mut lib_file = fs::File::open(&canon).ok()?;
            let lib_sha = binary_content_hash_in(&canon, &mut lib_file, cache_dir, started)?;
            found_libs.insert(canon.clone(), lib_sha);
            if let Some(sub_deps) = parse_dynamic_deps(&mut lib_file) {
                queue.push_back((canon, sub_deps));
            }
        }
    }

    Some(found_libs.into_iter().collect())
}

fn respects_path(cache: &Path, path: &OsStr) -> bool {
    respects_path_in(cache, path, &crate::store::forge_home().join("cache"))
}

fn respects_path_in(cache: &Path, path: &OsStr, cache_dir: &Path) -> bool {
    let key = respects_path_cache_key(cache, path);
    let cache_file = cache_dir.join(RESPECTS_CACHE_FILE);
    let valid = |v: &str| matches!(v, "0" | "1");
    if let Some(key) = key.as_deref() && let Some(v) = kv_cache_get(&cache_file, key, valid) {
        return v == "1";
    }
    // Keep explicit ccache compiler/path configs in charge instead of installing aliases.
    let mut cmd = Command::new(cache);
    cmd.env("PATH", path).args(["--get-config=compiler", "--get-config=path"]);
    let Ok(out) = crate::child::output(&mut cmd) else { return false };
    let ok = out.status.success() && out.stdout == b"\n\n";
    if out.status.success() && let Some(key) = key {
        kv_cache_put(&cache_file, &key, if ok { "1" } else { "0" }, MAX_RESPECTS_ENTRIES, valid);
    }
    ok
}

fn make_wrappers(path: &[PathBuf], cache: &Path) -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    let cache_binary = cache.canonicalize().ok()?;
    let drivers: Vec<_> = DRIVERS
        .iter()
        .copied()
        .filter(|name| {
            find(path, name.as_ref())
                .and_then(|p| p.canonicalize().ok())
                .is_some_and(|c| c != cache_binary && compiler_file(&c).is_some())
        })
        .collect();
    if drivers.is_empty() {
        return None;
    }
    let mut hash = Hasher::derive_key("forge store v2 native wrapper dir");
    hash.field(executable.as_os_str().as_encoded_bytes());
    hash.field(cache.as_os_str().as_encoded_bytes());
    for driver in &drivers {
        hash.field(driver);
    }
    let dir = std::path::absolute(crate::store::forge_home()).ok()?.join("cache").join(WRAPPER_DIR).join(hash.hex());
    let fresh = match crate::store::with_private_parent(&dir, || fs::DirBuilder::new().mode(0o700).create(&dir)) {
        Ok(()) => true,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(_) => return None,
    };
    for (name, target) in drivers.into_iter().map(|n| (n, cache)).chain([(CHECK, executable.as_path())]) {
        if !ensure_alias(&dir.join(name), target, fresh) {
            return None;
        }
    }
    Some(dir)
}

fn ensure_alias(link: &Path, target: &Path, fresh: bool) -> bool {
    let matches = || fs::read_link(link).is_ok_and(|p| p == target);
    (!fresh && matches()) || symlink(target, link).is_ok() || matches()
}

/// Reject compiler wrappers and shebang scripts whose target identity cannot be checked.
fn compiler_file(path: &Path) -> Option<fs::File> {
    if matches!(
        path.file_name()?.to_str()?,
        "ccache" | "sccache" | "distcc" | "icecc" | "cachepot" | "buildcache" | "kache"
    ) {
        return None;
    }
    let mut magic = [0; 2];
    let mut file = fs::File::open(path).ok()?;
    file.read_exact(&mut magic).ok()?;
    (&magic != b"#!").then_some(file)
}

fn pinned_xcode() -> Option<(OsString, OsString)> {
    if !cfg!(target_os = "macos")
        || ["TOOLCHAINS", "xcrun_nocache", "xcrun_log", "xcrun_verbose"]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
    {
        return None;
    }
    let (developer, sdk) = (std::env::var_os("DEVELOPER_DIR")?, std::env::var_os("SDKROOT")?);
    (Path::new(&developer).is_absolute() && Path::new(&sdk).is_absolute()).then_some((developer, sdk))
}

fn session_cc() -> Option<PathBuf> {
    let (developer, sdk) = pinned_xcode()?;
    if std::env::var_os(XCODE_DEVELOPER).as_ref() != Some(&developer)
        || std::env::var_os(XCODE_SDK).as_ref() != Some(&sdk)
        || !Path::new(&sdk).is_dir()
    {
        return None;
    }
    let session = PathBuf::from(std::env::var_os("__FORGE_SESSION")?);
    let tools = fs::read_to_string(crate::wrapper::link_tools_file(&session)).ok()?;
    let cc = Path::new(&developer).join("Toolchains/XcodeDefault.xctoolchain/usr/bin/cc");
    (Path::new(tools.lines().next()?) == cc).then(|| cc.canonicalize().ok()).flatten()
}

#[cfg(target_os = "macos")]
fn xcode_sdk_identity(root: &Path, hash: &mut Hasher) -> Option<()> {
    let canonical = root.canonicalize().ok()?;
    hash.field(root.as_os_str().as_encoded_bytes());
    hash.field(canonical.as_os_str().as_encoded_bytes());
    let mut settings = false;
    for name in ["SDKSettings.json", "SDKSettings.plist", "System/Library/CoreServices/SystemVersion.plist"] {
        hash.field(name);
        match fs::read(canonical.join(name)) {
            Ok(data) => {
                settings |= name.starts_with("SDKSettings.");
                hash.field(data);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => hash.field([]),
            Err(_) => return None,
        }
    }
    settings.then_some(())
}

pub(super) fn compiler_identity(compiler: &Path) -> Option<String> {
    compiler_identity_in(compiler, &crate::store::forge_home().join("cache"), SystemTime::now())
}

fn compiler_identity_in(compiler: &Path, cache_dir: &Path, started: SystemTime) -> Option<String> {
    let resolved = if cfg!(target_os = "macos") && compiler.parent() == Some(Path::new("/usr/bin")) {
        (compiler == Path::new("/usr/bin/cc"))
            .then(session_cc)
            .flatten()
            .or_else(|| {
                let driver = crate::front::xcrun(&["--find", compiler.file_name()?.to_str()?])?;
                Path::new(&driver).canonicalize().ok()
            })?
    } else {
        compiler.canonicalize().ok()?
    };
    let mut file = compiler_file(&resolved)?;
    let content_sha = binary_content_hash_in(&resolved, &mut file, cache_dir, started)?;
    let shared_libs = toolchain_shared_lib_hashes_in(&resolved, &mut file, cache_dir, started)?;
    let mut hash = Hasher::derive_key("forge store v3 native compiler");
    #[cfg(target_os = "macos")]
    if compiler.parent() == Some(Path::new("/usr/bin"))
        || resolved.ancestors().any(|p| p.extension() == Some(OsStr::new("xctoolchain")))
    {
        // Query implicit SDK without setting SDKROOT (which can alter output object bytes).
        let root = std::env::var_os("SDKROOT")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| crate::front::xcrun(&["--show-sdk-path"]).map(PathBuf::from))?;
        xcode_sdk_identity(&root, &mut hash)?;
    }
    hash.field(resolved.as_os_str().as_encoded_bytes());
    hash.field(&content_sha);
    for (lib_path, lib_sha) in shared_libs {
        hash.field("shared-lib");
        hash.field(lib_path.as_os_str().as_encoded_bytes());
        hash.field(&lib_sha);
    }
    for &name in TOOL_ENV.iter().flat_map(|names| names.iter()) {
        hash.field(name);
        hash.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    Some(hash.hex())
}

pub(super) fn run(argv0: &OsStr, args: &mut impl Iterator<Item = OsString>) -> Option<u8> {
    let name = Path::new(argv0).file_name()?;
    if DRIVERS.iter().any(|driver| name == *driver) {
        return Some(native_objects::run(name, &args.collect::<Vec<_>>()));
    }
    if name != CHECK || std::env::var_os(WRAPPERS).is_none() {
        return None;
    }
    let Some(identity) = args.next().and_then(|path| compiler_identity(Path::new(&path))) else {
        return Some(1);
    };
    println!("{identity}");
    Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn replace(path: &Path, bytes: &[u8]) {
        let copy = path.with_extension("copy");
        fs::write(&copy, bytes).unwrap();
        fs::rename(&copy, path).unwrap();
    }

    #[test]
    fn aliases_unrelated_run_and_respects_cache() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("native-alias-respects");
        let (alias, cache) = (dir.join("cc"), dir.join("ccache-target"));
        assert!(ensure_alias(&alias, &cache, true) && ensure_alias(&alias, &cache, false) && ensure_alias(&alias, &cache, true));
        assert!(!ensure_alias(&alias, &dir.join("other"), false) && fs::read_link(alias).unwrap() == cache);

        let mut args = std::iter::once(OsString::from("build"));
        assert!(run(OsStr::new("forge"), &mut args).is_none() && args.next().as_deref() == Some(OsStr::new("build")));

        let (cache_dir, log, fake) = (dir.join("cache"), dir.join("calls"), dir.join("ccache"));
        let write_fake = |dst: &Path, out: &str| {
            fs::write(dst, format!("#!/bin/sh\necho call >> '{}'\nprintf '{out}'\n", log.display())).unwrap();
            fs::set_permissions(dst, fs::Permissions::from_mode(0o755)).unwrap();
        };
        write_fake(&fake, "\\n\\n");
        let path = OsStr::new("/usr/bin:/bin");
        assert!(respects_path_in(&fake, path, &cache_dir) && respects_path_in(&fake, path, &cache_dir));
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 1);
        let replaced = dir.join("ccache.new");
        write_fake(&replaced, "custom\\n\\n");
        fs::rename(&replaced, &fake).unwrap();
        assert!(!respects_path_in(&fake, path, &cache_dir) && !respects_path_in(&fake, path, &cache_dir));
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 2);
        for i in 0..24 { assert!(!respects_path_in(&fake, &OsString::from(format!("/usr/bin:/bin:/opt/p{i}")), &cache_dir)); }
        let files: Vec<_> = fs::read_dir(&cache_dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(files, vec![OsString::from(RESPECTS_CACHE_FILE)]);
        assert_eq!(fs::read_to_string(cache_dir.join(RESPECTS_CACHE_FILE)).unwrap().lines().count(), MAX_RESPECTS_ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sdk_replacement_at_the_same_path_changes_native_identity() {
        let sdk = crate::store::test_dir("sdk-identity");
        let fp = || { let mut h = Hasher::derive_key("forge store v2 xcode sdk identity test"); xcode_sdk_identity(&sdk, &mut h)?; Some(h.hex()) };
        assert!(fp().is_none());
        fs::write(sdk.join("SDKSettings.json"), b"SDK build A").unwrap();
        let first = fp().unwrap();
        fs::write(sdk.join("SDKSettings.json"), b"SDK build B").unwrap();
        assert_ne!(fp().unwrap(), first);
        fs::remove_dir_all(sdk).unwrap();
    }

    #[test]
    fn identity_and_binary_hash_memo_semantics() {
        let dir = crate::store::test_dir("binary-hash-memo");
        let (cache_dir, bin, cache_file) = (dir.join("cache"), dir.join("tool"), dir.join("cache").join(BINARY_HASH_CACHE_FILE));
        fs::write(&bin, b"\x7fELFbinary-payload-1").unwrap();
        let (ino1, id1) = (fs::metadata(&bin).unwrap().ino(), compiler_identity(&bin).unwrap());
        replace(&bin, b"\x7fELFbinary-payload-1");
        assert!(fs::metadata(&bin).unwrap().ino() != ino1 && compiler_identity(&bin).unwrap() == id1);
        replace(&bin, b"\x7fELFbinary-payload-2");
        assert_ne!(compiler_identity(&bin).unwrap(), id1);

        let hash = |p: &Path, now| binary_content_hash_in(p, &mut fs::File::open(p).unwrap(), &cache_dir, now).unwrap();
        let exp = blake3::hash(b"\x7fELFbinary-payload-2").to_hex().to_string();
        assert!(hash(&bin, SystemTime::UNIX_EPOCH) == exp && !cache_file.exists());
        let settled = SystemTime::now() + Duration::from_secs(10);
        assert!(hash(&bin, settled) == exp && fs::read_to_string(&cache_file).unwrap().lines().count() == 1 && hash(&bin, settled) == exp);
        fs::write(&bin, b"\x7fELFbinary-payload-3").unwrap();
        assert_eq!(hash(&bin, SystemTime::now() + Duration::from_secs(10)), blake3::hash(b"\x7fELFbinary-payload-3").to_hex().to_string());
        let batch = SystemTime::now() + Duration::from_secs(10);
        for i in 0..(MAX_BINARY_HASH_ENTRIES + 8) {
            let p = dir.join(format!("bin-{i}"));
            fs::write(&p, format!("\x7fELFtool-{i}")).unwrap();
            let _ = hash(&p, batch);
        }
        assert_eq!(fs::read_to_string(&cache_file).unwrap().lines().count(), MAX_BINARY_HASH_ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }

    fn synthetic_elf64(needed: &[&str], runpath: Option<&str>) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut push_s = |s: &str| { let o = strtab.len() as u64; strtab.extend_from_slice(s.as_bytes()); strtab.push(0); o };
        let needed_offs: Vec<u64> = needed.iter().map(|s| push_s(s)).collect();
        let runpath_off = runpath.map(&mut push_s);
        let (ehdr, phdr, dyn_off, base) = (64u64, 56u64, 176u64, 0x1000u64);
        let dyn_sz = ((needed_offs.len() + usize::from(runpath_off.is_some()) + 3) as u64) * 16;
        let (strtab_off, total) = (dyn_off + dyn_sz, dyn_off + dyn_sz + strtab.len() as u64);
        let mut img = vec![0u8; total as usize];
        let put = |b: &mut [u8], at: usize, src: &[u8]| b[at..at + src.len()].copy_from_slice(src);
        put(&mut img, 0, b"\x7fELF\x02\x01\x01");
        for (at, v) in [(16, 3u16), (52, ehdr as u16), (54, phdr as u16), (56, 2u16)] { put(&mut img, at, &v.to_le_bytes()); }
        put(&mut img, 32, &ehdr.to_le_bytes());
        for (idx, ty, off, va, sz) in [(0usize, 1u32, 0, base, total), (1, 2, dyn_off, base + dyn_off, dyn_sz)] {
            let p = ehdr as usize + idx * phdr as usize;
            put(&mut img, p, &ty.to_le_bytes());
            for (d, v) in [(8, off), (16, va), (32, sz), (40, sz)] { put(&mut img, p + d, &v.to_le_bytes()); }
        }
        let mut dyns: Vec<(u64, u64)> = needed_offs.into_iter().map(|o| (1, o)).collect();
        if let Some(o) = runpath_off { dyns.push((29, o)); }
        dyns.extend([(5, base + strtab_off), (10, strtab.len() as u64), (0, 0)]);
        for (i, (t, v)) in dyns.into_iter().enumerate() {
            put(&mut img, dyn_off as usize + i * 16, &t.to_le_bytes());
            put(&mut img, dyn_off as usize + i * 16 + 8, &v.to_le_bytes());
        }
        put(&mut img, strtab_off as usize, &strtab);
        img
    }

    fn synthetic_macho64(dylibs: &[&str], rpaths: &[&str]) -> Vec<u8> {
        let (mut cmds, mut ncmds) = (Vec::new(), 0u32);
        for (id, hdr, items) in [(0x0000_000Cu32, 24usize, dylibs), (0x8000_001Cu32, 12, rpaths)] {
            for &s in items {
                let (sz, at) = ((hdr + s.len() + 1 + 7) & !7, cmds.len());
                cmds.resize(at + sz, 0);
                for (d, v) in [(0, id), (4, sz as u32), (8, hdr as u32)] { cmds[at + d..at + d + 4].copy_from_slice(&v.to_le_bytes()); }
                cmds[at + hdr..at + hdr + s.len()].copy_from_slice(s.as_bytes());
                ncmds += 1;
            }
        }
        let mut img = vec![0u8; 32 + cmds.len()];
        img[0..4].copy_from_slice(&[0xCF, 0xFA, 0xED, 0xFE]);
        img[16..20].copy_from_slice(&ncmds.to_le_bytes());
        img[20..24].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
        img[32..].copy_from_slice(&cmds);
        img
    }

    #[test]
    fn compiler_identity_tracks_elf_and_macho_shared_libs() {
        let settled = SystemTime::now() + Duration::from_secs(10);
        let check_lib = |clang: &Path, cache_dir: &Path, lib: &Path, v1: &[u8], v2: &[u8]| {
            let id1 = compiler_identity_in(clang, cache_dir, settled).unwrap();
            let old_ino = fs::metadata(lib).unwrap().ino();
            replace(lib, v1);
            assert!(fs::metadata(lib).unwrap().ino() != old_ino && compiler_identity_in(clang, cache_dir, settled).unwrap() == id1);
            replace(lib, v2);
            assert_ne!(compiler_identity_in(clang, cache_dir, settled).unwrap(), id1);
        };
        let dir = crate::store::test_dir("compiler-identity-shlibs");
        let (cache_dir, bin_dir, lib_dir) = (dir.join("cache"), dir.join("bin"), dir.join("lib"));
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let (elf_cc, libclang, libllvm) = (bin_dir.join("clang-elf"), lib_dir.join("libclang-cpp.so.18"), lib_dir.join("libLLVM.so.18"));
        fs::write(&elf_cc, synthetic_elf64(&["libclang-cpp.so.18", "libc.so.6"], Some("$ORIGIN/../lib"))).unwrap();
        fs::write(&libclang, synthetic_elf64(&["libLLVM.so.18"], Some("$ORIGIN"))).unwrap();
        fs::write(&libllvm, b"\x7fELFllvm-v1").unwrap();
        let _ = compiler_identity_in(&elf_cc, &cache_dir, settled).unwrap();
        assert_eq!(fs::read_to_string(cache_dir.join(BINARY_HASH_CACHE_FILE)).unwrap().lines().count(), 3);
        check_lib(&elf_cc, &cache_dir, &libllvm, b"\x7fELFllvm-v1", b"\x7fELFllvm-v2");
        fs::remove_file(&libllvm).unwrap();
        assert!(compiler_identity_in(&elf_cc, &cache_dir, settled).is_none());

        let (macho_cc, dylib) = (bin_dir.join("clang-macho"), lib_dir.join("libLLVM.dylib"));
        fs::write(&macho_cc, synthetic_macho64(&["@rpath/libLLVM.dylib", "/usr/lib/libSystem.B.dylib"], &["@loader_path/../lib"])).unwrap();
        fs::write(&dylib, b"macho-llvm-v1").unwrap();
        check_lib(&macho_cc, &cache_dir, &dylib, b"macho-llvm-v1", b"macho-llvm-v2");
        fs::remove_dir_all(dir).unwrap();
    }
}
