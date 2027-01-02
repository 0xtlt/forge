//! Avoid a second frontend invocation for a self-contained release build.
//! A miss is only a request for Blood to decide. Never use this for a run,
//! an external input or a diagnostic mode.
use super::super::{Job, cc::Link, checks::look_up};
use super::{FileIdentity, Hasher, Members, Product, State, write};
use std::fs;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub(in crate::forge_blood) mod objects;
pub(in crate::forge_blood) mod system;
mod workspace;

pub(super) const RECEIPT: &str = "unchanged";
const NATIVE_ONLY: &str = "native-only";
const SOURCES: &str = "workspace-sources";

struct Workspace {
    paths: Vec<PathBuf>,
    program: String,
    content: Option<String>,
}

pub(in crate::forge_blood) fn output_lock(job: &Job<'_>) -> Option<fs::File> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !job.run && !job.script && !absent(Path::new("workspace.blood")) {
        let pair = job.opts.rest.windows(2).find(|args| args[0] == "-o")?;
        let lock = workspace::lock_output(Path::new(&pair[1]))?;
        // Blood can outlive Forge and still publish this output.
        crate::scheduler::share_with_children(&lock);
        return Some(lock);
    }
    let _ = job;
    None
}

pub(in crate::forge_blood) struct Inputs {
    digest: String,
    message: String,
    output: String,
    // A cold import may put the standard pack itself in the cursor.
    // These identities retain ctime, unlike the stable receipt key.
    packs: Vec<(FileIdentity, String)>,
    archives: Vec<PathBuf>,
    workspace: Option<Workspace>,
    // A native link plan is eligible only with an unambiguous tool.
    pub(in crate::forge_blood) linker: Option<PathBuf>,
}

fn regular(path: &Path) -> Option<fs::Metadata> {
    let md = fs::symlink_metadata(path).ok()?;
    md.is_file().then_some(md)
}

fn files(path: &Path) -> Option<Vec<PathBuf>> {
    let mut list = fs::read_dir(path)
        .ok()?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    list.sort_unstable_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
    Some(list)
}

// Blood selects an ELF linker by executable name, but its proof
// takes the first nonempty regular file of that name. Decline ambiguous
// shadows and inaccessible candidates instead of guessing which one ran.
fn executable(path: &Path) -> Option<bool> {
    is_executable(fs::metadata(path))
}

fn is_executable(metadata: std::io::Result<fs::Metadata>) -> Option<bool> {
    match metadata {
        Ok(m) if m.is_file() && m.len() > 0 && m.mode() & 0o111 != 0 => Some(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(false),
        _ => None,
    }
}

// Mirror link_elf_lld on Linux. For a version selected in /usr/bin or
// /bin the proof still requires a PATH match. An LLVM installation outside
// PATH can also win via --ld-path, in which case Blood uses that exact path.
fn linker() -> Option<PathBuf> {
    linker_on(&std::env::var("PATH").ok()?)
}

fn linker_on(path: &str) -> Option<PathBuf> {
    let begun = std::time::Instant::now();
    let dirs: Vec<_> = std::env::split_paths(path).collect();
    if dirs.iter().any(|d| !d.is_absolute()) {
        return None;
    }
    let names = (16..=23)
        .rev()
        .map(|n| format!("ld.lld-{n}"))
        .chain(["ld.lld".to_string(), "ld".to_string()]);
    let (first, rest) = dirs.split_at(dirs.len().min(super::super::NEAR));
    for name in names {
        for dir in first {
            let path = dir.join(&name);
            if executable(&path)? {
                return Some(path);
            }
        }
        // Keep the order of a serial search: a candidate that is not clear
        // only matters if no earlier directory has the linker.
        let found = look_up(begun, rest, |dir| fs::metadata(dir.join(&name)));
        for (dir, found) in rest.iter().zip(found) {
            if is_executable(found)? {
                return Some(dir.join(&name));
            }
        }
        for dir in ["/usr/bin", "/bin"] {
            if executable(&Path::new(dir).join(&name))? {
                return None;
            }
        }
        if name == "ld.lld-23" {
            for file in ["ld.lld-23", "ld.lld"] {
                for dir in ["/usr/lib/llvm-23/bin", "/opt/homebrew/opt/lld@23/bin"] {
                    let path = Path::new(dir).join(file);
                    if executable(&path)? {
                        return Some(path);
                    }
                }
            }
        }
        if name == "ld.lld" {
            let dirs = (16..=22).rev().flat_map(|version| {
                [
                    format!("/usr/lib/llvm-{version}/bin"),
                    format!("/opt/homebrew/opt/lld@{version}/bin"),
                ]
            });
            for dir in dirs.chain(["/opt/homebrew/opt/lld/bin".into()]) {
                let path = Path::new(&dir).join("ld.lld");
                if executable(&path)? {
                    return Some(path);
                }
            }
        }
    }
    None
}

fn hash_linker(path: &Path, h: &mut Hasher) -> Option<()> {
    let real = path.canonicalize().ok()?;
    let identity = FileIdentity::from_path(&real)?;
    h.field(path.as_os_str().as_encoded_bytes());
    h.field(real.as_os_str().as_encoded_bytes());
    h.field(identity.stamp_string());
    h.field(super::program_digest(&real)?);
    (FileIdentity::from_path(path)? == identity).then_some(())
}

pub(super) fn absent(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

fn generic_store(binary: &Path) -> Option<()> {
    let dir = binary.parent()?;
    if binary.file_name()? != "blood" {
        return None;
    }
    // A pointer (even a dangling symlink) can override the generic store.
    // Leave all slot selection and its errors to Blood.
    for name in ["std-store.current", "../share/blood/std-store.current"] {
        if !absent(&dir.join(name)) {
            return None;
        }
    }
    Some(())
}

// The distribution ships the std store next to the executable. Include
// every file identity, including files added or replaced in place.
fn standard(
    path: &Path,
    h: &mut Hasher,
    packs: &mut Vec<(FileIdentity, String)>,
    archives: &mut Vec<PathBuf>,
    depth: u8,
) -> Option<()> {
    if depth == 0 || !fs::symlink_metadata(path).ok()?.is_dir() {
        return None;
    }
    for p in files(path)? {
        h.field(p.as_os_str().as_encoded_bytes());
        let meta = fs::symlink_metadata(&p).ok()?;
        if meta.is_dir() {
            standard(&p, h, packs, archives, depth - 1)?;
        } else if meta.is_file() {
            if p.extension().is_some_and(|ext| ext == "a") {
                archives.push(p.clone());
            }
            let mut identity = FileIdentity::from_metadata(&meta)?;
            if matches!(
                p.file_name()?.to_str()?,
                "backing.pack" | "intern.pack" | "memo.pack"
            ) {
                // A cold import hard-links these packs, changing only ctime.
                // Recheck the bytes on any stamp change, including ctime,
                // before accepting an otherwise identical file.
                let started = std::time::SystemTime::now();
                let digest = super::program_digest(&p)?;
                if FileIdentity::from_path(&p)? != identity {
                    return None;
                }
                h.field(&digest);
                if meta.nlink() > 1 && identity.settled(started) {
                    packs.push((identity, digest));
                }
                identity.ctime = 0;
                identity.ctime_nsec = 0;
            }
            h.field(identity.stamp_string());
            h.field(meta.mode().to_le_bytes());
        } else {
            return None;
        }
    }
    Some(())
}

// Blood admits native inputs only through the manifest. Accept
// a standalone declaration with scalar fields and a flat list of runtime
// capabilities. No dependencies, FFI, custom roots, batches or link flags.
fn entry<'a>(mut manifest: &'a str, requested: Option<&'a str>) -> Option<&'a str> {
    while manifest.trim_start().starts_with("///") {
        manifest = manifest.trim_start().split_once('\n')?.1;
    }
    let fields = manifest
        .trim()
        .strip_prefix("Package")?
        .trim()
        .strip_prefix('{')?
        .strip_suffix('}')?;
    let mut entry = None;
    let mut name = None;
    let mut version = None;
    let mut caps = false;
    for line in fields.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let (key, value) = line.split_once(':')?;
        if key.trim() == "caps" && !caps {
            let list = value.trim().strip_prefix('[')?.strip_suffix(']')?;
            if !list
                .split(',')
                .all(|c| matches!(c.trim(), ".Fs" | ".Process" | ".Clock" | ".Env" | ".Stdio"))
            {
                return None;
            }
            caps = true;
            continue;
        }
        let text = value.trim().strip_prefix('"')?.strip_suffix('"')?;
        if text.is_empty()
            || !text
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return None;
        }
        let slot = match key.trim() {
            "name" => &mut name,
            "version" => &mut version,
            "entry" => &mut entry,
            _ => return None,
        };
        if slot.replace(text).is_some() {
            return None;
        }
    }
    name?;
    requested.or(entry)
}

// Follow pkg_walk_names for a package with the default source root.
// A nested package is a boundary only while its regular manifest exists.
// Never descend into Git metadata or follow a link, even for an ignored file.
fn sources(
    dir: &Path,
    output: Option<&str>,
    depth: u8,
    budget: &mut u64,
    h: &mut Hasher,
) -> Option<()> {
    if depth == 0 {
        return None;
    }
    for path in files(dir)? {
        let name = path.file_name()?.to_str()?;
        let md = fs::symlink_metadata(&path).ok()?;
        if md.is_dir() {
            if name == ".git" && output.is_some() {
                continue;
            }
            if name.starts_with('.') || name.ends_with(".blood") || Some(name) == output {
                return None;
            }
            let manifest = path.join("package.blood");
            if absent(&manifest) {
                sources(&path, None, depth - 1, budget, h)?;
            } else {
                regular(&manifest)?;
                h.field("nested package");
                h.field(path.as_os_str().as_encoded_bytes());
            }
            continue;
        }
        if !md.is_file() {
            return None;
        }
        if Some(name) == output
            || name == "package.blood"
            || matches!(
                name,
                "README.md" | "AGENTS.md" | ".gitignore" | ".gitattributes"
            )
            || name.ends_with(".c")
        {
            continue;
        }
        if name.starts_with('.')
            || !name.ends_with(".blood")
            || name == "workspace.blood"
            || md.len() > 4 * 1024 * 1024
        {
            return None;
        }
        *budget = budget.checked_sub(md.len())?;
        let source = fs::read_to_string(&path).ok()?;
        if ["comptime", "@embed", "@include"]
            .iter()
            .any(|key| source.contains(key))
        {
            return None;
        }
        h.field("source");
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(source);
    }
    Some(())
}

fn standard_root(job: &Job<'_>) -> Option<PathBuf> {
    let binary = job.blood.canonicalize().ok()?;
    let mut magic = [0; 4];
    fs::File::open(&binary).ok()?.read_exact(&mut magic).ok()?;
    if &magic != b"\x7fELF" {
        return None;
    }
    generic_store(&binary)?;
    if binary != job.blood {
        generic_store(job.blood)?;
    }
    let std = binary.with_file_name("std-store");
    regular(&std.join("sysroot.k2"))?;
    Some(std)
}

// Only the content memo survives this pass. Read all inputs, including
// the selection and file stamps, again under the database lock.
pub(super) fn prime_standard(job: &Job<'_>) -> Option<()> {
    if !cfg!(target_os = "linux")
        || job.mode != super::super::Mode::Forge
        || job.run
        || job.json
        || job.database != super::super::Database::Private
        || !job.opts.rest.iter().any(|a| a == "--release")
    {
        return None;
    }
    let mut h = Hasher::derive_key("forge blood standard pack prefetch");
    standard(
        &standard_root(job)?,
        &mut h,
        &mut Vec::new(),
        &mut Vec::new(),
        10,
    )
}

impl Inputs {
    pub(in crate::forge_blood) fn read(job: &Job<'_>) -> Option<Self> {
        if !cfg!(target_os = "linux")
            || job.mode != super::super::Mode::Forge
            || job.run
            || job.json
            || job.database != super::super::Database::Private
        {
            return None;
        }
        let (verb, requested, release, out, file) = match job.opts.rest.as_slice() {
            [verb, release, out, file] => (verb, None, release, out, file),
            [verb, name, release, out, file]
                if name.contains('.')
                    && !name.ends_with(".blood")
                    && name.split('.').all(|s| {
                        !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    }) =>
            {
                (verb, Some(name.as_str()), release, out, file)
            }
            _ => return None,
        };
        if verb != "build"
            || release != "--release"
            || out != "-o"
            || file.ends_with(".blood")
            || file.starts_with(['-', '.'])
            || file.contains('/')
            || file.is_empty()
        {
            return None;
        }
        let cwd = std::env::current_dir().ok()?;
        let workspace = !absent(&cwd.join("workspace.blood"));
        for dir in cwd.ancestors() {
            for name in ["workspace.blood", ".blood-version", "blood-toolchain"] {
                if name == "workspace.blood" && dir == cwd {
                    continue;
                }
                if !absent(&dir.join(name)) {
                    return None;
                }
            }
        }
        let mut h = Hasher::derive_key("forge blood release inputs v4");
        let mut env = std::collections::BTreeMap::new();
        for (k, v) in std::env::vars_os() {
            let key = k.to_str()?;
            let allowed = match key {
                "BLOOD_CPU" | "BLOOD_CALLS" | "BLOOD_JOBS" => true,
                "BLOOD_DIR" => job.blood.parent() == Some(Path::new(&v)),
                "BLOOD_TOOLCHAIN" => v == "local",
                "BLOOD_TOOLCHAIN_AUTO" => v == "0",
                "LD_PRELOAD" | "LD_AUDIT" | "LD_DEBUG" | "LLD_REPRODUCE" => false,
                _ => !key.starts_with("BLOOD_") && !key.starts_with("B2_"),
            };
            if !allowed {
                return None;
            }
            // Include Blood's raw link and build-product inputs. BLOOD_CC,
            // COMPILER_PATH and GCC_EXEC_PREFIX already disable this path.
            if key.starts_with("BLOOD_")
                || matches!(
                    key,
                    "PATH"
                        | "LLD_VERSION"
                        | "LIBRARY_PATH"
                        | "LD_LIBRARY_PATH"
                        | "LD_RUN_PATH"
                        | "DYLD_LIBRARY_PATH"
                        | "DYLD_FRAMEWORK_PATH"
                        | "SDKROOT"
                        | "MACOSX_DEPLOYMENT_TARGET"
                        | "IPHONEOS_DEPLOYMENT_TARGET"
                        | "TVOS_DEPLOYMENT_TARGET"
                        | "WATCHOS_DEPLOYMENT_TARGET"
                        | "XROS_DEPLOYMENT_TARGET"
                        | "LIB"
                        | "LIBPATH"
                        | "LINK"
                        | "_LINK_"
                        | "TOOLCHAINS"
                        | "INCLUDE"
                        | "ZERO_AR_DATE"
                        | "ANDROID_NDK_HOME"
                        | "ANDROID_NDK_ROOT"
                        | "NDK_HOME"
                        | "ANDROID_HOME"
                        | "ANDROID_SDK_ROOT"
                        | "CLANG_NO_DEFAULT_CONFIG"
                        | "SOURCE_DATE_EPOCH"
                        | "TZ"
                        | "VCINSTALLDIR"
                        | "VCToolsInstallDir"
                        | "WindowsSdkDir"
                        | "WindowsSDKVersion"
                        | "UniversalCRTSdkDir"
                        | "UCRTVersion"
                        | "DEVELOPER_DIR"
                        | "HOME"
                        | "XDG_CACHE_HOME"
                        | "XDG_CONFIG_HOME"
                        | "XDG_DATA_HOME"
                        | "LC_MESSAGES"
                        | "LC_CTYPE"
                        | "TMPDIR"
                        | "LANG"
                        | "LC_ALL"
                        | "NO_COLOR"
                        | "TERM"
                )
            {
                env.insert(k, v);
            }
        }
        for (k, v) in env {
            h.field(k.as_encoded_bytes());
            h.field(v.as_encoded_bytes());
        }
        if std::env::var_os("BLOOD_CPU").is_some() {
            let cpu = fs::read_to_string("/proc/cpuinfo").ok()?;
            for line in cpu.lines().take_while(|line| !line.is_empty()) {
                if line.starts_with("flags")
                    || line.starts_with("model name")
                    || line.starts_with("microcode")
                {
                    h.field(line);
                }
            }
        }
        let std = standard_root(job)?;
        let mut packs = Vec::new();
        let mut archives = Vec::new();
        standard(&std, &mut h, &mut packs, &mut archives, 10)?;
        let (entry, workspace) = if workspace {
            if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                return None;
            }
            let name = requested?;
            (
                name.to_owned(),
                Some(workspace::snapshot(&cwd, name, file, &mut h)?),
            )
        } else {
            let manifest = cwd.join("package.blood");
            if regular(&manifest)?.len() > 4 * 1024 * 1024 {
                return None;
            }
            let source = fs::read_to_string(manifest).ok()?;
            let entry = entry(&source, requested)?.to_owned();
            h.field(source);
            sources(&cwd, Some(file), 10, &mut (16 * 1024 * 1024), &mut h)?;
            (entry, None)
        };
        let message = format!("ok: built {entry} -> {file}\n");
        let linker = linker()?;
        hash_linker(&linker, &mut h)?;
        // Clang can prefer a sibling to Blood's PATH lookup.
        let sibling = job
            .clang
            .canonicalize()
            .ok()?
            .with_file_name(linker.file_name()?);
        let ambiguous = sibling != linker && executable(&sibling)?;
        if ambiguous {
            hash_linker(&sibling, &mut h)?;
        }
        let workspace = if let Some(paths) = workspace {
            // The state key covers driver contents. Bind a workspace
            // receipt to these installations too, as for Clang and LLD.
            let forge = std::env::current_exe().ok()?;
            for tool in [job.blood, &forge] {
                h.field(tool.as_os_str().as_encoded_bytes());
                h.field(FileIdentity::from_path(tool)?.stamp_string());
            }
            let program = super::super::cc::program_key(&job.clang, &linker)?;
            h.field(&program);
            Some(Workspace {
                paths,
                program,
                content: None,
            })
        } else {
            None
        };
        Some(Self {
            digest: h.hex(),
            workspace,
            message,
            output: file.clone(),
            packs,
            archives,
            linker: (!ambiguous).then_some(linker),
        })
    }

    pub(in crate::forge_blood) fn workspace(&self) -> bool {
        self.workspace.is_some()
    }

    pub(in crate::forge_blood) fn enable_workspace(&mut self, dir: &Path) -> std::io::Result<()> {
        if let Some(workspace) = &mut self.workspace {
            workspace.content = workspace::closed(&workspace.paths);
            if workspace.content.is_some() {
                fs::write(
                    dir.join(system::ENABLED),
                    serde_json::to_vec(&self.archives)?,
                )?;
            }
        }
        Ok(())
    }

    // A previous attempt can decline a workspace even after a successful
    // link. Let Blood check its own receipt in that case. This hint never
    // authorizes a shortcut, and any change gives the check a fresh chance.
    pub(super) fn needs_link(&self, build: &Path) -> bool {
        self.workspace()
            && !fs::read_to_string(build.join(NATIVE_ONLY)).is_ok_and(|s| s == self.digest)
    }

    pub(super) fn pack_digest(&self, id: FileIdentity) -> Option<String> {
        self.packs
            .iter()
            .find(|(seen, _)| *seen == id)
            .map(|(_, digest)| digest.clone())
    }

    fn key(&self, state: &State, product: &Product) -> Option<String> {
        let build = state.build();
        let mut h = Hasher::derive_key("forge blood release receipt v2");
        h.field(&self.digest);
        h.field(&self.message);
        if self.workspace() {
            // This digest was measured under read leases on both sides
            // of the link. The inventory binds it to those file versions.
            let sources = fs::read_to_string(build.join(SOURCES)).ok()?;
            if !super::valid_blob_id(&sources) {
                return None;
            }
            h.field(sources);
            h.field(system::check(&build)?);
        }
        h.field(build.as_os_str().as_encoded_bytes());
        if product.path != std::env::current_dir().ok()?.join(&self.output) {
            return None;
        }
        h.field(serde_json::to_vec(product).ok()?);
        let receipts = files(&build.join("finished"))?;
        let [receipt] = receipts.as_slice() else {
            return None;
        };
        regular(receipt)?;
        h.field(receipt.file_name()?.as_encoded_bytes());
        h.field(fs::read(receipt).ok()?);
        Some(h.hex())
    }

    pub(in crate::forge_blood) fn hit(
        &self,
        state: &State,
        job: &Job<'_>,
    ) -> Option<(Members, Link)> {
        // Authenticate and consume the same product record, including
        // the executable digest and the list of application objects.
        let product = state.product()?;
        let receipt = fs::read_to_string(state.build().join(RECEIPT));
        let link = match &receipt {
            Ok(saved) if self.key(state, &product)? == *saved => Link::Native,
            Err(e)
                if !self.workspace()
                    && e.kind() == std::io::ErrorKind::NotFound
                    && self.relinked(state, &product) =>
            {
                Link::Restored
            }
            _ => return None,
        };
        // Workspace sources use settled file identities. Always rehash
        // the executable itself, independently of any saved product stamp.
        let seen = (!self.workspace()).then(|| state.build().join("seen"));
        let image = super::verified_file(
            &product.path,
            &product.digest,
            seen.as_deref(),
            Some(product.mode),
        )?;
        if product.objects.is_empty() {
            return None;
        }
        for (name, hash, by) in &product.objects {
            if name.is_empty()
                || !super::valid_blob_id(hash)
                || super::attested(state.dir(), hash).as_ref() != Some(by)
            {
                return None;
            }
        }
        // Never combine an earlier input inventory with a later repair
        // of a damaged output. Hold the original descriptor throughout.
        if self.workspace() && Inputs::read(job)?.key(state, &product)? != receipt.ok()? {
            return None;
        }
        image.still_named(&product.path)?;
        Some((product.objects, link))
    }

    pub(in crate::forge_blood) fn save(&mut self, state: &State, job: &Job<'_>, dir: &Path) {
        // Only a new checked ELF link with no foreign compilation can
        // certify a workspace. A previous native receipt is insufficient.
        let build = state.build();
        if let Some(workspace) = &self.workspace {
            if regular(&dir.join("linked")).is_none() || state.product().is_none() {
                return;
            }
            let _ = write(&build.join(NATIVE_ONLY), self.digest.as_bytes());
            let Some(content) = &workspace.content else {
                return;
            };
            if !absent(&dir.join("foreign-job"))
                || system::save(dir, &build).is_none()
                || linker()
                    .and_then(|path| {
                        super::super::cc::confirm_program(
                            dir,
                            &job.clang,
                            &path,
                            &workspace.program,
                        )
                    })
                    .is_none()
                || workspace::closed(&workspace.paths).as_ref() != Some(content)
                || write(&build.join(SOURCES), content.as_bytes()).is_err()
            {
                return;
            }
        }
        if fs::read(dir.join("report")).is_ok_and(|s| s == self.message.as_bytes())
            && fs::metadata(dir.join("diagnostics")).is_ok_and(|m| m.len() == 0)
            && let Some(now) = Inputs::read(job)
            && now.digest == self.digest
            && let Some(product) = state.product()
            && let Some(key) = self.key(state, &product)
            && (!self.workspace()
                || super::verified_file(&product.path, &product.digest, None, Some(product.mode))
                    .is_some())
        {
            self.packs = now.packs;
            let saved = write(&build.join(RECEIPT), key.as_bytes());
            if !self.workspace() {
                let _ = self.index_objects(state, dir);
            } else if saved.is_ok() {
                let _ = fs::remove_file(build.join(NATIVE_ONLY));
            }
        }
    }

    pub(in crate::forge_blood) fn report(&self) {
        use std::io::Write;
        let _ = std::io::stdout().write_all(self.message.as_bytes());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_long_path_keeps_the_order_of_the_linker_search() {
        let temp = crate::private_tmp::PrivateDir::new("linkers").unwrap();
        let root = temp.path();
        let put = |dir: &str, mode: u32| {
            let file = root.join(dir).join("ld.lld-23");
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, "linker").unwrap();
            fs::set_permissions(&file, fs::Permissions::from_mode(mode)).unwrap();
            file
        };
        let first = put("first", 0o755);
        put("second", 0o755);
        put("shadow", 0o644);
        for missing in [0, 50] {
            let search = |dirs: &[&str]| {
                let missing = (0..missing).map(|i| root.join(format!("missing {i}")));
                let dirs = missing.chain(dirs.iter().map(|dir| root.join(dir)));
                linker_on(std::env::join_paths(dirs).unwrap().to_str().unwrap())
            };
            assert_eq!(search(&["first", "second"]).as_ref(), Some(&first));
            assert_eq!(search(&["first", "shadow"]).as_ref(), Some(&first));
            assert_eq!(search(&["shadow", "first"]), None);
        }
    }
}
