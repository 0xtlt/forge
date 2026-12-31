//! The first key describes the action. Its candidates carry compiler-discovered
//! inputs (including system headers and rustc env-dep lines) for revalidation.
use super::leaf::Leaf;
use super::*;
use crate::{forge_zig::probes, hash, private_tmp::PrivateDir};
#[cfg(unix)]
use std::sync::OnceLock;
use std::collections::btree_map::Entry;
use std::time::SystemTime;
use store::{InflightLock, InflightOutcome, Manifest, Store};

#[cfg(target_os = "macos")]
use crate::native_objects::forge_cc::NativePrefix;

#[cfg(target_os = "macos")]
pub(super) struct CppUnit {
    pub label: String,
    pub cmd: Command,
    pub path: PathBuf,
    pub dest: PathBuf,
}

enum Pass<'a> {
    #[cfg(target_os = "macos")]
    Collect(&'a mut Vec<CppUnit>),
    #[cfg(target_os = "macos")]
    Compile(&'a NativePrefix),
    Leaf(Leaf<'a>),
    Zig(&'a probes::Hub),
}

pub struct Cache {
    store: Option<Store>,
    #[cfg(unix)]
    c_identity: OnceLock<Option<String>>,
    #[cfg(unix)]
    cxx_identity: OnceLock<Option<String>>,
    #[cfg(unix)]
    blood_cc_identity: OnceLock<Option<String>>,
    explain: bool,
    context: String,
    #[cfg(unix)]
    base: PathBuf,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Driver {
    C,
    Cxx,
    Swift,
    Rust,
    RustEntry,
    RustIr { required: bool },
    Zig,
    Blood { cacheable: bool, jobs: usize },
    Compose,
}

pub fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    let bytes = bytes.as_ref();
    if fs::read(path).is_ok_and(|b| b == bytes) {
        return Ok(());
    }
    let tmp = PrivateDir::new_in(path.parent().unwrap(), "write")?;
    let file = tmp.path().join("new");
    fs::write(&file, bytes)?;
    fs::rename(file, path)?;
    Ok(())
}

fn digest(p: &Path) -> Result<String> {
    Ok(hash::hex_of(&fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?))
}

#[cfg(unix)]
fn snapshot_stable(id: &store::FileIdentity, started: SystemTime) -> bool {
    // A whole-second ctime can hide an in-place edit and revert between
    // the two identity and content checks.
    id.ctime_nsec != 0 || id.settled(started)
}

fn unchanged(p: &str, d: &str) -> bool {
    if d == "missing" {
        return fs::metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
    }
    digest(Path::new(p)).is_ok_and(|v| v == d)
}

fn valid(m: &Manifest, key: &str, count: usize) -> bool {
    m.crate_name == format!("hub-{key}")
        && m.outputs.len() == count
        && m.inputs.iter().all(|(p, sha)| unchanged(p, sha))
        && m.env.iter().all(|(k, v)| env::var(k).ok() == *v)
}

impl Cache {
    pub fn new(opt: &Options, plan: &Plan, base: &Path) -> Self {
        let store = if opt.no_store {
            None
        } else {
            Store::open(&Store::resolve_root(base).path).ok()
        };
        Self {
            store,
            #[cfg(unix)]
            c_identity: OnceLock::new(),
            #[cfg(unix)]
            cxx_identity: OnceLock::new(),
            #[cfg(unix)]
            blood_cc_identity: OnceLock::new(),
            #[cfg(unix)]
            base: base.to_owned(),
            explain: opt.explain,
            context: format!("{:?} release={}", plan.target, opt.release),
        }
    }
    fn report(&self, what: &str, label: &str, key: &str) {
        if self.explain {
            jobs::note(format_args!("hub {what} {label} key={key}"))
        }
    }
    // Resolve local and Store hits before pricing a shared parse. The
    // second pass takes the ordinary publication lock and rechecks hits.
    #[cfg(target_os = "macos")]
    pub(super) fn cpp_group(&self, units: Vec<CppUnit>) -> Result<()> {
        let mut misses = Vec::new();
        for unit in units {
            self.action(&unit.label, Driver::Cxx, unit.cmd, &[unit.path], &unit.dest, Some(Pass::Collect(&mut misses)))?;
        }
        let prefix = self.store.as_ref().and_then(|_| {
            NativePrefix::new(misses.iter().map(|u| (&u.cmd, u.path.as_path())), self.explain)
        });
        for unit in misses {
            self.action(&unit.label, Driver::Cxx, unit.cmd, &[unit.path], &unit.dest, prefix.as_ref().map(Pass::Compile))?;
        }
        Ok(())
    }

    /// Return the Rust companion published or restored by this action, if any.
    pub fn run(
        &self,
        label: &str,
        driver: Driver,
        cmd: Command,
        files: &[PathBuf],
        dest: &Path,
    ) -> Result<Option<PathBuf>> {
        self.action(label, driver, cmd, files, dest, None)
    }

    pub(super) fn zig(&self, label: &str, cmd: Command, files: &[PathBuf], dest: &Path, probe: Option<&probes::Hub>) -> Result<()> {
        self.action(label, Driver::Zig, cmd, files, dest, probe.map(Pass::Zig))?;
        Ok(())
    }

    pub(super) fn leaf(
        &self,
        label: &str,
        driver: Driver,
        cmd: Command,
        files: &[PathBuf],
        dest: &Path,
        leaf: Leaf<'_>,
    ) -> Result<Option<String>> {
        let reason = self.action(label, driver, cmd, files, dest, Some(Pass::Leaf(leaf)))?;
        Ok(reason.map(fs::read_to_string).transpose()?)
    }

    fn action(
        &self,
        label: &str,
        driver: Driver,
        mut cmd: Command,
        files: &[PathBuf],
        dest: &Path,
        pass: Option<Pass<'_>>,
    ) -> Result<Option<PathBuf>> {
        let mut h = Hasher::derive_key("forge hub impl v3");
        let program = Path::new(cmd.get_program());
        let wrapped = cmd.get_args().any(|a| a == "--forge-mode=forge");
        let identity = match driver {
            _ if wrapped => crate::ir_front_end::program_digest(program),
            #[cfg(unix)]
            Driver::C | Driver::Cxx => (if driver == Driver::C {
                &self.c_identity
            } else {
                &self.cxx_identity
            })
            .get_or_init(|| crate::native_cache::compiler_identity(program))
            .clone(),
            // Windows has no native compiler fingerprint or include-shadow
            // scanner yet. Never reuse an object with untracked inputs.
            #[cfg(not(unix))]
            Driver::C | Driver::Cxx => None,
            _ => crate::ir_front_end::program_digest(program),
        };
        let mut cacheable = identity.is_some();
        let zig = match &pass {
            Some(Pass::Zig(probe)) => {
                probe.compiler.key(&mut h, &probe.builtin);
                Some(&probe.compiler)
            }
            _ => None,
        };
        // A failed probe or a custom library tree leaves Zig uncached.
        if driver == Driver::Zig && zig.is_none() {
            cacheable = false;
        }
        if let Driver::Blood {
            cacheable: blood_cacheable,
            ..
        } = driver
        {
            cacheable &= blood_cacheable;
            let blood_bin = super::blood::blood_program();
            cacheable &= super::blood::toolchain_identity(&blood_bin, &mut h);
            #[cfg(unix)]
            {
                if crate::native_objects::OPAQUE_ENV
                    .iter()
                    .any(|name| env::var_os(name).is_some())
                {
                    cacheable = false;
                }
                let clang = crate::ir_front_end::program(
                    "clang",
                    env::var("BLOOD_CC")
                        .ok()
                        .filter(|v| !v.trim().is_empty())
                        .as_deref(),
                );
                let c_id = self
                    .blood_cc_identity
                    .get_or_init(|| crate::native_cache::compiler_identity(&clang))
                    .clone();
                cacheable &= c_id.is_some();
                h.field(c_id.unwrap_or_default());
            }
            for name in [
                "FORGE_BLOOD_BIN",
                "BLOOD_CPU",
                "BLOOD_OPT",
                "BLOOD_STD_STORE",
                "BLOOD_TOOLCHAIN",
                "BLOOD_TOOLCHAIN_AUTO",
                "BLOOD_CC",
                "BLOOD_LD",
                "LLD_VERSION",
                "BLOOD_KEEP_SYMS",
                "CCC_OVERRIDE_OPTIONS",
                "CC_PRINT_OPTIONS",
            ] {
                h.field(name);
                h.field(env::var_os(name).unwrap_or_default().as_encoded_bytes());
            }
        }
        h.field(identity.unwrap_or_default());
        if wrapped && !matches!(driver, Driver::Blood { .. }) {
            // The frontend driver owns compiler fingerprinting and fallback
            // provenance. Never bypass it with a wrapper-only key.
            cacheable = false;
        }
        #[cfg(unix)]
        if driver == Driver::Swift && !wrapped {
            // Ask the selected driver (including FORGE_SWIFT_BIN) which
            // toolchain it uses. A launcher can outlive its frontend.
            let mut swift = hash::Hasher::derive_key("forge hub swift toolchain");
            let sdk = cmd
                .get_args()
                .skip_while(|a| *a != "-sdk")
                .nth(1)
                .ok_or("missing Swift SDK")?;
            cacheable &= crate::forge_swift::toolchain_frontend(program)
                .and_then(|frontend| crate::forge_swift::key_the_compiler(&mut swift, &frontend, Path::new(sdk)))
                .is_ok();
            h.field(swift.hex());
            // The release driver has its own dependency discovery and cache.
            cacheable &= cmd.get_args().any(|a| a == "-Onone");
        }
        let mut dests = vec![dest.to_owned()];
        if driver == Driver::Compose {
            dests.push(dest.with_added_extension("libs"))
        }
        let mut companion = None;
        if matches!(driver, Driver::RustIr { .. }) {
            let path = dest.with_added_extension("hub-ir");
            dests.push(path.clone());
            companion = Some(path);
            let forge = crate::ir_front_end::program_digest(&env::current_exe()?);
            cacheable &= forge.is_some();
            h.field("hub rust ir v2");
            h.field(forge.unwrap_or_default());
        }
        // Only a native fallback can hit this key. Bind its rejection
        // to both compilers, the export contract and the native action,
        // including all discovered headers and include-shadow checks.
        let mut required_leaf = false;
        if let Some(Pass::Leaf(leaf)) = &pass {
            let forge = crate::ir_front_end::program_digest(Path::new(leaf.frontend.get_program()));
            cacheable &= forge.is_some() && self.store.is_some();
            h.field("hub native leaf v1");
            h.field(forge.unwrap_or_default());
            h.field(leaf.lang);
            h.field(&leaf.interface.abi_hash);
            for arg in leaf.frontend.get_args() {
                h.field(arg.as_encoded_bytes());
            }
            for key in ["FORGE_NATIVE_CACHE", "FORGE_CC_TIMEOUT", "FORGE_NATIVE_TIMEOUT"] {
                h.field(env::var_os(key).unwrap_or_default().as_encoded_bytes());
            }
            let reason = dest.with_added_extension("native");
            dests.push(reason.clone());
            companion = Some(reason);
            required_leaf = leaf.required;
        }
        h.field(&self.context);
        h.field(label);
        h.field(program.as_os_str().as_encoded_bytes());
        h.field((cmd.get_args().len() as u64).to_le_bytes());
        for arg in cmd.get_args() {
            h.field(arg.as_encoded_bytes());
        }
        for (name, value) in cmd.get_envs() {
            h.field(name.as_encoded_bytes());
            h.field(value.unwrap_or_default().as_encoded_bytes());
        }
        h.field(env::current_dir()?.as_os_str().as_encoded_bytes());
        for key in [
            "PATH",
            "SDKROOT",
            "DEVELOPER_DIR",
            "MACOSX_DEPLOYMENT_TARGET",
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "OBJC_INCLUDE_PATH",
            "OBJCPLUS_INCLUDE_PATH",
            "RUSTUP_TOOLCHAIN",
            "RUSTUP_HOME",
            "ZIG_LIB_DIR",
            "ZIG_LIBC",
            "NIX_CFLAGS_COMPILE",
            "NIX_CFLAGS_LINK",
            "NIX_LDFLAGS",
            "LIBRARY_PATH",
            "COMPILER_PATH",
            "GCC_EXEC_PREFIX",
            "SOURCE_DATE_EPOCH",
        ] {
            h.field(key);
            h.field(env::var_os(key).unwrap_or_default().as_encoded_bytes())
        }
        if driver == Driver::Zig {
            for name in ["ZIG_LOCAL_CACHE_DIR", "ZIG_GLOBAL_CACHE_DIR"] {
                h.field(name);
                h.field(env::var_os(name).unwrap_or_default().as_encoded_bytes());
            }
        }
        let mut inputs = BTreeMap::new();
        for p in files {
            let sha = digest(p)?;
            h.field(p.as_os_str().as_encoded_bytes());
            h.field(&sha);
            inputs.insert(p.clone(), sha);
        }
        let key = h.hex();
        let local = dest.with_added_extension("manifest");
        let old = fs::read_to_string(&local).ok().and_then(|s| Manifest::parse(&s));
        if cacheable
            && let Some(m) = &old
            && valid(m, &key, dests.len())
            && dests
                .iter()
                .zip(&m.outputs)
                .all(|(p, o)| digest(p).is_ok_and(|d| d == o.sha))
        {
            if required_leaf {
                return Err(format!("required native LTO: {label}: {}", fs::read_to_string(&dests[1])?).into());
            }
            self.report("local", label, &key);
            return Ok(companion);
        }
        #[cfg(target_os = "macos")]
        let collecting = cacheable && self.store.is_some() && matches!(pass, Some(Pass::Collect(_)));
        #[cfg(not(target_os = "macos"))]
        let collecting = false;
        let mut leader = None;
        if cacheable && let Some(store) = &self.store {
            if !collecting {
                match store.try_inflight_lock(&key) {
                    Ok(InflightLock::Leader(guard)) => leader = Some(guard),
                    Ok(InflightLock::Waiter(waiter)) => {
                        let _ = waiter.wait();
                    }
                    Err(_) => {}
                }
            }
            for (p, m) in store.manifests(&key) {
                if valid(&m, &key, dests.len())
                    && let Ok(blobs) = m
                        .outputs
                        .iter()
                        .map(|o| store.read_blob(&o.sha))
                        .collect::<std::io::Result<Vec<_>>>()
                {
                    if required_leaf {
                        return Err(format!("required native LTO: {label}: {}", String::from_utf8_lossy(&blobs[1])).into());
                    }
                    for (dst, bytes) in dests.iter().zip(blobs) {
                        write(dst, bytes)?
                    }
                    write(&local, m.to_text())?;
                    store.touch(&p);
                    self.report("restore", label, &key);
                    return Ok(companion);
                }
            }
        }
        #[cfg(target_os = "macos")]
        if collecting && let Some(Pass::Collect(misses)) = pass {
            misses.push(CppUnit { label: label.to_owned(), cmd, path: files[0].clone(), dest: dest.to_owned() });
            return Ok(None);
        }
        self.report("compile", label, &key);
        if self.explain {
            let changed = old
                .as_ref()
                .and_then(|m| m.inputs.iter().find(|(p, d)| !unchanged(p, d)));
            jobs::note(format_args!(
                "  {}",
                changed.map_or("new action, options or missing output", |(p, _)| p)
            ));
        }
        let tmp = PrivateDir::new_in(dest.parent().unwrap(), "compile")?;
        let output = tmp.path().join(dest.file_name().unwrap());
        let dep = tmp.path().join("deps.d");
        match driver {
            Driver::Swift => {
                cmd.arg("-o").arg(&output);
                if cmd.get_args().any(|a| a == "-Onone") {
                    cmd.current_dir(tmp.path())
                        .args(["-disable-bridging-pch", "-emit-dependencies"]);
                }
            }
            Driver::C | Driver::Cxx => {
                cmd.args(["-MD", "-MP", "-MF"]).arg(&dep).arg("-o").arg(&output);
            }
            Driver::RustIr { .. } | Driver::Rust | Driver::RustEntry => {
                if companion.is_some() {
                    cmd.arg(format!("--emit=llvm-ir={}", tmp.path().join("unit.ll").display()));
                }
                let emit = if driver == Driver::RustEntry { "obj" } else { "link" };
                cmd.arg(format!("--emit=dep-info={},{emit}", dep.display()))
                    .arg("-o")
                    .arg(&output);
            }
            Driver::Zig => {
                cmd.arg(format!("-femit-bin={}", output.display()));
            }
            Driver::Blood { .. } => {
                // Keep `-o staticlib.a` deterministic inside the module's
                // private workspace dir so `forge blood`'s private DB can
                // reuse retained archives without triggering a clean retry.
                let _ = fs::remove_file(
                    cmd.get_current_dir()
                        .expect("Blood workspace dir")
                        .join("staticlib.a"),
                );
                cmd.arg("-o").arg("staticlib.a");
            }
            Driver::Compose => {
                cmd.arg("--emit=link")
                    .arg(format!(
                        "--print=native-static-libs={}",
                        output.with_added_extension("libs").display()
                    ))
                    .arg("-o")
                    .arg(&output);
            }
        }
        // The export shim includes the provider source. Snapshot direct
        // includes before invoking the compiler, even on a cold build where
        // there is no depfile yet. A save during compilation still prevents
        // publication even if the original contents are restored.
        #[cfg(unix)]
        let mut snapshots = BTreeMap::new();
        #[cfg(unix)]
        let mut candidates = BTreeSet::new();
        #[cfg(unix)]
        let generated = if matches!(driver, Driver::C | Driver::Cxx) {
            let dir = cmd.get_args().skip_while(|a| *a != "-I").nth(1)
                .map(Path::new).ok_or("missing generated C include directory")?;
            for p in files {
                if let Some(paths) = crate::native_objects::hub_header_candidates(p, dir, &self.base) {
                    candidates.extend(paths);
                } else {
                    cacheable = false;
                }
            }
            for p in files.iter().chain(&candidates) {
                if let Ok(md) = p.metadata()
                    && md.is_file()
                    && let Some(id) = store::FileIdentity::from_metadata(&md)
                    && let Ok(sha) = inputs.get(p).cloned().map_or_else(|| digest(p), Ok)
                {
                    snapshots.insert(p.clone(), (id, sha));
                }
            }
            Some(dir.to_owned())
        } else {
            None
        };
        let started = SystemTime::now();
        let compiled = match pass {
            #[cfg(target_os = "macos")]
            Some(Pass::Compile(prefix)) if prefix.compile(&cmd, &files[0], &dep, &output) => {
                self.report("pch", label, &key);
                true
            }
            Some(Pass::Leaf(leaf)) => {
                self.report("candidate", label, &key);
                if let Some(rejection) = leaf.attempt(label, &cmd, &output)? {
                    // A signal says nothing about the module's eligibility.
                    cacheable &= rejection.cacheable;
                    // A native compile must create its own object and depfile.
                    for path in [&output, &dep] {
                        if path.try_exists()? {
                            fs::remove_file(path)?;
                        }
                    }
                    fs::write(tmp.path().join(dests[1].file_name().unwrap()), rejection.reason)?;
                    false
                } else {
                    // Revalidate even frontend hits. Only native rejections
                    // belong to the outer cache.
                    cacheable = false;
                    dests.truncate(1);
                    companion = None;
                    true
                }
            }
            _ => false,
        };
        if !compiled {
            let status = if let Driver::Blood { jobs, .. } = driver {
                // Pass `BLOOD_JOBS` and `--forge-explain` after key computation
                // so parallelism and logging flags never split Blood's cache key,
                // and route stdout to stderr so `forge run` stdout stays clean.
                let mut run_cmd = Command::new(cmd.get_program());
                if let Some(dir) = cmd.get_current_dir() {
                    run_cmd.current_dir(dir);
                }
                for (k, v) in cmd.get_envs() {
                    match v {
                        Some(v) => {
                            run_cmd.env(k, v);
                        }
                        None => {
                            run_cmd.env_remove(k);
                        }
                    }
                }
                run_cmd.env("BLOOD_JOBS", jobs.to_string());
                let mut args: Vec<_> = cmd.get_args().map(|a| a.to_os_string()).collect();
                if self.explain {
                    args.insert(1, std::ffi::OsString::from("--forge-explain"));
                }
                run_cmd.args(args);
                let out = crate::child::output(&mut run_cmd)
                    .map_err(|e| format!("{label}: {run_cmd:?}: {e}"))?;
                jobs::forward_to_stderr(&out)?;
                if out.status.success() {
                    let staged_out = cmd
                        .get_current_dir()
                        .expect("Blood workspace dir")
                        .join("staticlib.a");
                    fs::rename(&staged_out, &output)?;
                }
                out.status
            } else {
                jobs::status(&mut cmd).map_err(|e| format!("{label}: {cmd:?}: {e}"))?
            };
            if !status.success() {
                return Err(format!("{label}: compiler rejected module ({status})").into());
            }
        }
        #[cfg(unix)]
        if let Driver::RustIr { required } = driver
            && !super::rust_lto::capture(&output, &tmp.path().join("unit.ll"), label, required)?
        {
            // Still validate dependencies and publish rustc's original rlib.
            // Neither cache may serve this incomplete action on the next build.
            cacheable = false;
            dests.truncate(1);
            if let Some(path) = companion.take() {
                let _ = fs::remove_file(path);
            }
        }
        let mut m = Manifest {
            stderr: hash::hex_of(b""),
            crate_name: format!("hub-{key}"),
            created: store::now_secs(),
            ..Manifest::default()
        };
        let mut reusable = cacheable && zig.is_none_or(probes::Toolchain::valid);
        // A snapshot lets us skip the timestamp margin on fine clocks.
        let discovered = |p: &Path| -> Result<(String, bool)> {
            let sha = digest(p)?;
            #[cfg(unix)]
            if let Some((id, _)) = snapshots.get(p) {
                return Ok((sha, snapshot_stable(id, started)));
            }
            let md = fs::metadata(p)?;
            Ok((sha, store::settled(&md, started) && md.modified()? < started))
        };
        if driver == Driver::Swift && cmd.get_args().any(|a| a == "-Onone") {
            let text = fs::read_to_string(tmp.path().join(format!("fh1_{label}.d")))?;
            let paths = crate::forge_swift::dependencies(&text);
            reusable &= !paths.is_empty();
            for p in paths {
                if let Entry::Vacant(input) = inputs.entry(tmp.path().join(p)) {
                    let (sha, stable) = discovered(input.key())?;
                    reusable &= stable;
                    input.insert(sha);
                }
            }
        }
        if matches!(driver, Driver::C | Driver::Cxx | Driver::Rust | Driver::RustEntry | Driver::RustIr { .. }) {
            let text = fs::read_to_string(dep)?;
            let (paths, vars) = wrapper::parse_depinfo(&text);
            m.env = vars;
            for path in paths {
                // GCC and Clang quote make metacharacters in -MD output.
                // rustc writes these characters literally.
                let p = if matches!(driver, Driver::C | Driver::Cxx)
                    && (path.contains("$$") || path.contains("\\#"))
                {
                    PathBuf::from(path.replace("$$", "$").replace("\\#", "#"))
                } else {
                    PathBuf::from(path.as_ref())
                };
                if let Entry::Vacant(input) = inputs.entry(p) {
                    let (sha, settled) = discovered(input.key())?;
                    reusable &= settled;
                    input.insert(sha);
                }
            }
        }
        #[cfg(unix)]
        if let Some(generated) = generated {
            for p in inputs.keys().filter(|p| !files.contains(p)) {
                match crate::native_objects::hub_header_candidates(p, &generated, &self.base) {
                    Some(paths) => candidates.extend(paths),
                    None => {
                        reusable = false;
                        break;
                    }
                }
            }
            for p in candidates {
                if inputs.contains_key(&p) {
                    continue;
                }
                match fs::metadata(&p) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        inputs.insert(p, "missing".into());
                    }
                    Ok(md) if md.is_file() => {
                        let (sha, settled) = discovered(&p)?;
                        reusable &= settled;
                        inputs.insert(p, sha);
                    }
                    _ => {
                        reusable = false;
                        break;
                    }
                }
            }
        }
        // An edit reverted before the compiler exits can leave the same
        // bytes on disk but a different object. Check the file identity too.
        #[cfg(unix)]
        for (p, (id, sha)) in snapshots {
            reusable &= inputs.get(&p) == Some(&sha) && store::FileIdentity::from_path(&p) == Some(id);
        }
        for (p, d) in inputs {
            m.inputs.push((p.to_str().ok_or("non-UTF8 dependency path")?.into(), d))
        }
        if m.inputs.iter().any(|(p, d)| !unchanged(p, d)) {
            return Err(format!("inputs changed while compiling {label}, retry").into());
        }
        let mut blobs = vec![];
        for dst in &dests {
            let filename = dst.file_name().unwrap();
            let src = tmp.path().join(filename);
            let bytes = fs::read(&src)?;
            m.outputs.push(store::Output {
                sha: hash::hex_of(&bytes),
                rel: filename.to_string_lossy().into_owned(),
                size: bytes.len() as u64,
                exec: false,
            });
            fs::rename(src, dst)?;
            blobs.push(bytes);
        }
        if !reusable {
            self.report("uncached", label, &key);
            let _ = fs::remove_file(local);
            return Ok(companion);
        }
        write(&local, m.to_text())?;
        if let Some(store) = &self.store {
            let save = || -> std::io::Result<bool> {
                let Some(_lock) = store.write_lock()? else {
                    return Ok(false);
                };
                for blob in &blobs {
                    store.ingest_bytes(blob)?;
                }
                store.ingest_bytes(b"")?;
                store.write_manifest(&key, &wrapper::level2_key(&key, &m.inputs, &m.env), &m)?;
                Ok(true)
            };
            let saved = save().unwrap_or(false);
            if let Some(guard) = leader {
                guard.finish(if saved {
                    InflightOutcome::Shared
                } else {
                    InflightOutcome::Unshareable
                })
            }
        }
        Ok(companion)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn same_second_coarse_snapshot_cannot_rule_out_an_edit_and_revert() {
        use std::time::{Duration, UNIX_EPOCH};

        let id = store::FileIdentity { dev: 1, ino: 2, len: 3, mtime: 10, mtime_nsec: 0, ctime: 10, ctime_nsec: 0 };
        let started = UNIX_EPOCH + Duration::from_millis(10_500);
        assert!(!snapshot_stable(&id, started));
        assert!(snapshot_stable(&id, started + Duration::from_secs(3)));
        assert!(snapshot_stable(&store::FileIdentity { ctime_nsec: 499_999_999, ..id }, started));
    }

    #[test]
    fn only_normal_candidate_exits_cache_native_fallbacks() {
        let tmp = PrivateDir::new("leaf-signal").unwrap();
        let base = tmp.path();
        let source = base.join("provider.c");
        let dest = base.join("provider.o");
        fs::write(&source, "int gain(int x) { return x; }").unwrap();
        let interface = Interface::resolve("demo", 1, "dsp", host(), parse("fn gain(x:u32)->u32").unwrap()).unwrap();
        let store = Store::open(&base.join("store")).unwrap();
        let cache = Cache {
            store: Some(store),
            c_identity: OnceLock::new(),
            cxx_identity: OnceLock::new(),
            blood_cc_identity: OnceLock::new(),
            explain: false,
            context: "test".into(),
            base: base.to_owned(),
        };
        let marker = base.join("attempts");
        let compile = || {
            let mut native = Command::new("/usr/bin/cc");
            native.arg("-I").arg(base).arg("-c").arg(&source);
            let mut frontend = Command::new("/bin/sh");
            frontend.args(["-c", r#"if test -f "$0"; then echo again >> "$0"; exit 1; fi
echo once > "$0"; kill -KILL $$"#]).arg(&marker);
            let leaf = Leaf { frontend: &mut frontend, lang: "cpp", interface: &interface, required: false };
            cache.leaf("dsp", Driver::C, native, std::slice::from_ref(&source), &dest, leaf).unwrap().unwrap()
        };
        assert!(compile().contains("signal"));
        assert!(dest.is_file() && !dest.with_added_extension("manifest").exists());
        let normal = compile();
        assert!(normal.contains("exit status: 1"), "{normal}");
        assert!(dest.with_added_extension("manifest").exists());
        fs::remove_file(&dest).unwrap();
        assert_eq!(compile(), normal);
        assert_eq!(fs::read_to_string(marker).unwrap(), "once\nagain\n");
    }
}
