//! A single owner of the image. Keep the driver's exact argv for fallback.
//! A Swift plan is only replayed when it is a single, understood Clang link.
use super::build::{archive, checked, compiler};
use super::cache::write;
use super::*;
use crate::private_tmp::PrivateDir;
use object::{Object, ObjectSection, ObjectSymbol};
use serde::Serialize;
use std::ffi::OsString;

#[derive(Serialize)]
pub(crate) struct Body {
    #[serde(skip)]
    pub(crate) path: PathBuf,
    pub(crate) module: String,
    pub(crate) language: String,
    #[cfg(unix)]
    #[serde(skip)]
    pub(crate) provider: bool,
    pub(crate) ir: bool,
    pub(crate) digest: String,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

impl Body {
    pub(crate) fn objc(&self) -> bool {
        matches!(self.language.as_str(), "objc" | "objcpp")
    }
}

#[derive(Serialize)]
pub(crate) struct Edge {
    pub(crate) module: String,
    pub(crate) caller: String,
    pub(crate) provider: String,
    pub(crate) callee: String,
    pub(crate) status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
}

#[cfg(unix)]
#[derive(Default)]
pub(crate) struct Participation {
    pub(crate) merged: BTreeSet<PathBuf>,
    pub(crate) definitions: BTreeMap<PathBuf, BTreeSet<String>>,
    pub(crate) imported: BTreeSet<PathBuf>,
    pub(crate) edges: Vec<Edge>,
}

pub(super) struct Inputs {
    pub objects: Vec<PathBuf>,
    pub native: BTreeMap<PathBuf, String>,
    pub roots: Vec<String>,
}

#[derive(Serialize)]
pub(super) struct LinkPlan {
    target: String,
    kind: String,
    program: PathBuf,
    #[serde(skip)]
    argv: Vec<OsString>,
    arguments: Vec<String>,
    objects: Vec<PathBuf>,
    bodies: Vec<Body>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    edges: Vec<Edge>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    require_inline: Vec<String>,
    #[serde(skip)]
    definitions: BTreeMap<PathBuf, BTreeSet<String>>,
    #[cfg(unix)]
    #[serde(skip_serializing_if = "Option::is_none")]
    rust_index: Option<rust_lto::Artifact>,
    roots: Vec<String>,
    libraries: Vec<String>,
    public: Vec<String>,
    exports: BTreeSet<String>,
    #[serde(skip)]
    shared_flags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    go_image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) blood_package: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blood_image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_digest: Option<String>,
    contracts: BTreeMap<String, String>,
    allocator: &'static str,
    alloc_id: String,
    swift: bool,
    native: Option<Vec<String>>,
    lto: String,
    key: String,
}

pub(super) fn swift_target(cmd: &mut Command, target: &Target) -> Result<()> {
    let sdk = if let Some(dir) = env::var_os("SDKROOT").filter(|p| !p.is_empty()) {
        PathBuf::from(dir)
    } else {
        let out = Command::new("xcrun")
            .args(["--sdk", "macosx", "--show-sdk-path"])
            .output()?;
        if !out.status.success() {
            return Err("cannot resolve macOS SDK".into());
        }
        PathBuf::from(std::str::from_utf8(&out.stdout)?.trim())
    };
    cmd.arg("-sdk").arg(sdk);
    if !target.minimum_os.is_empty() {
        let arch = if target.triple.starts_with("aarch64") {
            "arm64"
        } else {
            "x86_64"
        };
        cmd.arg("-target")
            .arg(format!("{arch}-apple-macosx{}", target.minimum_os));
    }
    Ok(())
}

// Unlike forge_swift::Commands this never accepts a frontend job. Never
// reconstruct flags from a set: repetitions and their order are significant.
fn swift_link(text: &str, objects: &[PathBuf], output: &Path) -> Result<Vec<String>> {
    let lines = text.lines().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>();
    let [line] = lines.as_slice() else {
        return Err("expected one Swift link-only command".into());
    };
    let args = crate::forge_swift::words(line).ok_or("unreadable quoting in swiftc plan")?;
    if !Path::new(&args[0]).ends_with("clang") {
        return Err("swiftc did not select clang".into());
    }
    let mut it = args[1..].iter();
    let mut files = vec![];
    let mut out = None;
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" if out.is_none() => out = Some(Path::new(it.next().ok_or("missing output")?)),
            "--sysroot" | "-isysroot" | "-target" | "-L" | "-F" | "-framework" | "-rpath" | "-arch" => {
                it.next().ok_or("missing Swift driver flag value")?;
            }
            "-Xlinker" => {
                let flag = it.next().ok_or("missing linker flag")?;
                match flag.as_str() {
                    "-u" | "-rpath" | "-install_name" | "-undefined" | "-exported_symbols_list" | "-add_ast_path" => {
                        if it.next().map(String::as_str) != Some("-Xlinker") {
                            return Err(format!("missing argument to {flag}").into());
                        }
                        let value = it.next().ok_or("missing linker flag value")?;
                        if flag == "-undefined" && value != "dynamic_lookup" {
                            return Err(format!("unsupported Swift linker option {flag} {value}").into());
                        }
                    }
                    "-dead_strip" | "-no_warn_duplicate_libraries" => {}
                    _ => return Err(format!("unsupported Swift linker option {flag}").into()),
                }
            }
            "-dynamiclib" | "-shared" | "-fobjc-link-runtime" | "-pie" => {}
            _ if a.starts_with("--target=") || a.starts_with("-L") || a.starts_with("-F") || a.starts_with("-l") => {}
            _ if !a.starts_with(['-', '@']) && (a.ends_with(".o") || a.ends_with(".a")) => files.push(PathBuf::from(a)),
            _ => return Err(format!("unsupported Swift link argument {a}").into()),
        }
    }
    if files != objects || out != Some(output) {
        return Err("swiftc changed the ordered inputs or output".into());
    }
    Ok(args)
}
fn strings(args: &[OsString]) -> Result<Vec<String>> {
    args.iter()
        .map(|a| {
            a.to_str()
                .map(str::to_owned)
                .ok_or_else(|| "non-UTF8 driver argument".into())
        })
        .collect()
}

// Zig objects call NT APIs directly. The Hub C driver can be MinGW
// even when Forge itself was built for the MSVC Rust target.
fn zig_runtime_library(target: &Target, driver: &Path) -> Option<&'static str> {
    if !target.triple.contains("-windows-") {
        return None;
    }
    let name = driver.file_stem()?.to_str()?.to_ascii_lowercase();
    let tool = name.rsplit('-').find(|s| !s.starts_with(|c: char| c.is_ascii_digit()))?;
    matches!(tool, "cc" | "c++" | "gcc" | "g++" | "clang" | "clang++").then_some("-lntdll")
}

impl LinkPlan {
    pub(super) fn new(
        project: &Project,
        plan: &Plan,
        dir: &Path,
        inputs: Inputs,
        rust: build::Composition,
        archive: Option<allocator::PreparedArchive>,
    ) -> Result<Self> {
        let Inputs { mut objects, mut native, roots } = inputs;
        let mut libraries = rust.libraries;
        objects.extend(rust.archive.iter().cloned());
        let policy = archive
            .as_ref()
            .map_or(allocator::AllocatorPolicy::System, |a| a.policy);
        let alloc_id = allocator::compute_alloc_id(
            policy,
            &plan.target.triple,
            if policy.is_forge() {
                allocator::ArchiveKind::Hub.features(policy)
            } else {
                "system"
            },
            allocator::ENGINE_VERSION,
            archive.as_ref().map_or("", |a| &a.archive_hash),
            forge_allocator_core::classes::ABI_VERSION,
            policy.expected_layout_id().unwrap_or_default(),
            true,
            true,
        );
        if let Some(a) = &archive {
            objects.push(a.archive_path.clone());
        }

        let mut bodies = vec![];
        for path in &objects {
            let raw_stem = path.file_stem().unwrap().to_str().unwrap().split('.').next().unwrap();
            let is_blood_archive = path.to_string_lossy().ends_with(".blood.a");
            let module = if is_blood_archive {
                raw_stem.strip_prefix("lib").unwrap_or(raw_stem)
            } else {
                raw_stem
            };
            let bytes = fs::read(path)?;
            let lang = if let Some(a) = &archive
                && *path == a.archive_path
            {
                if blake3::hash(&bytes).to_hex().as_str() != a.archive_hash {
                    return Err("Hub allocator archive changed before link".into());
                }
                "allocator"
            } else if path.ends_with("group.a") {
                "go"
            } else if is_blood_archive {
                "blood"
            } else if rust.archive.as_ref() == Some(path) {
                "rust"
            } else if path.ends_with("compiler-rt.o") {
                "compiler-rt"
            } else if path.to_string_lossy().ends_with(".contract.o") {
                "contract"
            } else {
                &project.modules[module].lang
            };
            let ir = !matches!(lang, "contract" | "rust" | "allocator" | "compiler-rt" | "go" | "blood")
                && !native.contains_key(path) && forge::read_ir_payload(&bytes).is_some();
            bodies.push(Body {
                path: path.clone(),
                status: "native",
                reason: (!ir).then(|| native.remove(path).unwrap_or_else(|| "no embedded Forge IR".into())),
                module: module.to_owned(),
                language: lang.into(),
                #[cfg(unix)]
                provider: plan.interfaces.contains_key(module),
                ir,
                digest: blake3::hash(&bytes).to_hex().to_string(),
            });
        }
        let has = |lang: &str| plan.order.iter().any(|n| project.modules[n].lang == lang);
        let standalone_blood = blood::is_standalone(project, plan);
        if (has("go") || (has("blood") && !standalone_blood)) && cfg!(target_os = "linux") {
            libraries.extend(["-lpthread".into(), "-ldl".into(), "-lm".into()]);
        }
        if has("go") && cfg!(target_os = "macos") {
            libraries.extend([
                "-framework".into(),
                "CoreFoundation".into(),
                "-framework".into(),
                "Security".into(),
            ]);
        }
        let swift = has("swift");
        let cpp = has("cpp") || has("objcpp");
        if cpp {
            libraries.push(if cfg!(target_os = "macos") { "-lc++" } else { "-lstdc++" }.into());
        }
        if has("objc") || has("objcpp") {
            libraries.extend(["-framework".into(), "Foundation".into(), "-lobjc".into()]);
            // Executables and dylibs link the .m/.mm objects explicitly.
            // Static clients must also load category-only archive members.
            if plan.product.kind == "staticlib" {
                libraries.push("-Wl,-ObjC".into());
            }
        }
        for name in &plan.order {
            for framework in project.modules[name].frameworks() {
                libraries.extend(["-framework".into(), framework.clone()]);
            }
        }
        let mut cmd = if standalone_blood {
            Command::new(env::current_exe()?)
        } else if swift {
            compiler("swiftc", "FORGE_SWIFT_BIN")
        } else if cpp {
            compiler("c++", "CXX")
        } else {
            compiler("cc", "CC")
        };
        if has("zig") {
            libraries.extend(zig_runtime_library(&plan.target, Path::new(cmd.get_program())).map(String::from));
        }
        if swift {
            swift_target(&mut cmd, &plan.target)?;
        } else if !plan.target.minimum_os.is_empty() {
            cmd.arg(format!("-mmacosx-version-min={}", plan.target.minimum_os));
        }
        let mut exports = BTreeSet::new();
        let mut shared_flags = Vec::new();
        let client = plan.client.as_ref();
        let addon = client.is_some_and(|c| !c.php());
        let public = client.map_or(&plan.product.public, |c| &c.module.deps);
        if client.is_some() || matches!(plan.product.kind.as_str(), "cdylib" | "sharedlib" | "c-shared") {
            let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
            let image = if addon {
                for name in ["napi_register_module_v1", "node_api_module_get_api_version_v1"] {
                    exports.insert(format!("{prefix}{name}"));
                }
                format!("{}.node", plan.name)
            } else {
                for module in public {
                    exports.extend(plan.interfaces[module].public_symbols().map(|s| format!("{prefix}{s}")));
                }
                format!("lib{}{}", plan.name, env::consts::DLL_SUFFIX)
            };
            let list = dir.join("exports.list");
            let list_arg = list.to_str().ok_or("non-UTF8 export path")?;
            let symbols = exports.iter().cloned().collect::<Vec<_>>();
            if cfg!(target_os = "macos") {
                write(&list, symbols.join("\n") + "\n")?;
                cmd.arg(if swift { "-emit-library" } else { "-dynamiclib" });
                if addon {
                    shared_flags.extend(["-Xlinker", "-undefined", "-Xlinker", "dynamic_lookup"].map(str::to_owned));
                }
                shared_flags.extend(
                    [
                        "-Xlinker",
                        "-exported_symbols_list",
                        "-Xlinker",
                        list_arg,
                        "-Xlinker",
                        "-install_name",
                        "-Xlinker",
                        &format!("@rpath/{image}"),
                    ]
                    .map(str::to_owned),
                );
            } else if cfg!(target_os = "linux") {
                let global = if symbols.is_empty() {
                    String::new()
                } else {
                    format!("global: {};", symbols.join("; "))
                };
                write(&list, format!("{{ {global} local: *; }};\n"))?;
                // Keep calls to overlapping public modules in this image's resource registry.
                cmd.arg("-shared");
                shared_flags.push("-Wl,-Bsymbolic".into());
                // The runtime supplies Node-API symbols when loading the addon.
                if !addon {
                    shared_flags.push("-Wl,-z,defs".into());
                }
                // PHP FFI and addon hosts can dlclose the image while Go's
                // runtime threads are still running. Match Go's c-shared link.
                if client.is_some() && has("go") {
                    shared_flags.push("-Wl,-z,nodelete".into());
                }
                shared_flags.extend(
                    [
                        "-Xlinker",
                        "--version-script",
                        "-Xlinker",
                        list_arg,
                        &format!("-Wl,-soname,{image}"),
                    ]
                    .map(str::to_owned),
                );
            } else {
                return Err("Hub cdylib requires macOS or GNU/Linux".into());
            }
            for symbol in &exports {
                shared_flags.extend(["-Xlinker", "-u", "-Xlinker", symbol].map(str::to_owned));
            }
            cmd.args(&shared_flags);
        }
        for root in &roots {
            if swift {
                cmd.args(["-Xlinker", "-u", "-Xlinker", root.strip_prefix("-Wl,-u,").unwrap()]);
            } else {
                cmd.arg(root);
            }
        }
        cmd.args(&objects).args(&libraries);
        let argv = cmd.get_args().map(OsString::from).collect::<Vec<_>>();
        let arguments = strings(&argv)?;
        Ok(Self {
            target: plan.name.into(),
            kind: plan.product.kind.clone(),
            program: cmd.get_program().into(),
            argv,
            arguments,
            objects,
            bodies,
            edges: vec![],
            require_inline: vec![],
            definitions: BTreeMap::new(),
            #[cfg(unix)]
            rust_index: rust.index,
            roots,
            libraries,
            public: public.clone(),
            exports,
            shared_flags,
            go_image: None,
            blood_package: None,
            blood_image: None,
            client_digest: None,
            contracts: plan
                .interfaces
                .iter()
                .map(|(n, i)| (n.clone(), i.abi_hash.clone()))
                .collect(),
            allocator: policy.as_str(),
            alloc_id,
            swift,
            native: None,
            lto: "off".into(),
            key: String::new(),
        })
    }
    fn command(&self, output: &Path) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.argv).arg("-o").arg(output);
        cmd
    }
    fn fuse(
        &mut self,
        staged: &Path,
        product: &Path,
        target: &Target,
        scratch: &Path,
        store: &Path,
        required: bool,
    ) -> Result<()> {
        if cfg!(not(unix)) {
            return Err("native LTO is unavailable on this host".into());
        }
        for body in &self.bodies {
            let path = &body.path;
            if !body.ir {
                if required
                    && !matches!(
                        body.language.as_str(),
                        "contract" | "allocator" | "compiler-rt" | "rust"
                    )
                {
                    return Err(format!("{} has no Forge IR", path.display()).into());
                }
                continue;
            }
            let data = fs::read(path)?;
            let obj = object::File::parse(&*data)?;
            let host = matches!(
                (env::consts::ARCH, obj.architecture()),
                ("aarch64", object::Architecture::Aarch64) | ("x86_64", object::Architecture::X86_64)
            );
            if !host {
                return Err(format!("incompatible CPU in {}", path.display()).into());
            }
            if body.language != "swift"
                && let Some(name) = obj.sections().filter_map(|s| s.name().ok()).find(|n| {
                    forge_lto::swift::requires_owner(n) && !(body.objc() && *n == "__cfstring")
                })
            {
                return Err(format!("{} requires native metadata {name}", body.module).into());
            }
        }
        let mut cmd = self.command(staged);
        let args = if self.swift {
            let out = cmd.arg("-###").output()?;
            if !out.status.success() {
                return Err(format!("swiftc -### failed: {}", String::from_utf8_lossy(&out.stderr)).into());
            }
            swift_link(std::str::from_utf8(&out.stdout)?, &self.objects, staged)?
        } else {
            let mut args = vec![self.program.to_str().ok_or("invalid compiler path")?.to_owned()];
            args.extend(strings(&cmd.get_args().map(OsString::from).collect::<Vec<_>>())?);
            args
        };
        self.native = Some(args.clone());
        #[cfg(unix)]
        {
            let result = std::cell::OnceCell::new();
            let link = crate::native_objects::forge_cc::hub_link(
                Path::new(&args[0]),
                &args[1..],
                store,
                staged.to_str().ok_or("invalid output path")?,
                scratch,
                crate::native_objects::forge_cc::HubLink {
                    product,
                    target,
                    exports: &self.exports,
                    index: self.rust_index.as_ref(),
                    bodies: &self.bodies,
                    result: &result,
                    sites: &self.require_inline,
                    required,
                },
            );
            if let Err(why) = link {
                if let Some(result) = result.into_inner() {
                    self.edges = result.edges;
                }
                return Err(why.into());
            }
            let result = result.into_inner().ok_or("missing Hub participation report")?;
            self.lto = if !result.imported.is_empty() {
                "imported"
            } else if result.merged.len() > 1 {
                "fused"
            } else {
                "optimized"
            }
            .into();
            self.edges = result.edges;
            self.definitions = result.definitions;
            for body in &mut self.bodies {
                if result.merged.contains(&body.path) {
                    body.status = "merged";
                    body.reason = None;
                } else if result.imported.contains(&body.path) {
                    body.status = "imported";
                } else if body.ir {
                    let supplied = self.edges.iter().any(|e| e.provider == body.module && e.status == "imported");
                    body.reason = Some(if supplied { "native provider retained" } else { "no eligible calls" }.into());
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (product, target, scratch, store);
        Ok(())
    }
    fn verify_exports(&self, path: &Path) -> Result<()> {
        let data = fs::read(path)?;
        let file = object::File::parse(&*data)?;
        let actual = file
            .exports()?
            .into_iter()
            .map(|e| String::from_utf8_lossy(e.name()).into_owned())
            .collect::<BTreeSet<_>>();
        if actual != self.exports {
            return Err(format!(
                "unexpected cdylib exports: {:?}",
                actual.symmetric_difference(&self.exports).collect::<Vec<_>>()
            )
            .into());
        }
        // A Node-API reference on Mach-O has DYNAMIC_LOOKUP_ORDINAL.
        // There is no library to resolve. Check undefined names directly.
        let symbols = if file.format() == object::BinaryFormat::MachO {
            file.symbols()
        } else {
            file.dynamic_symbols()
        };
        for symbol in symbols.filter(|s| s.is_undefined()) {
            let name = symbol.name_bytes()?;
            if name.strip_prefix(b"_").unwrap_or(name).starts_with(b"fh1_") {
                return Err("unresolved Hub import in cdylib".into());
            }
        }
        Ok(())
    }
    fn go_flags(&self, plan: &Plan, dir: &Path) -> Result<String> {
        let mut args = self.roots.clone();
        args.extend(self.shared_flags.iter().cloned());
        if cfg!(target_os = "linux") {
            args.push("-Wl,--start-group".into());
        }
        let objects = dir.join("obj");
        let mut current = BTreeSet::new();
        // Object files must be linked even when no symbol references them
        // (constructors, categories). Keep real static libraries lazy.
        let object = |p: &PathBuf| p.extension().is_some_and(|e| e == "o");
        for group in self.objects.chunk_by(|a, b| object(a) && object(b)) {
            let path = go::immutable(&objects, group)?;
            let lib = path.to_str().ok_or("non-UTF8 archive path")?.to_owned();
            if !object(&group[0]) {
                args.push(lib);
            } else if cfg!(target_os = "macos") {
                args.extend(["-Xlinker".into(), "-force_load".into(), "-Xlinker".into(), lib]);
            } else {
                args.extend(["-Wl,--whole-archive".into(), lib, "-Wl,--no-whole-archive".into()]);
            }
            current.insert(path);
        }
        go::prune_archives(&objects, &current)?;
        if cfg!(target_os = "linux") {
            args.push("-Wl,--end-group".into());
        }
        if self.swift {
            let mut cmd = compiler("swiftc", "FORGE_SWIFT_BIN");
            swift_target(&mut cmd, &plan.target)?;
            let info = cmd.arg("-print-target-info").output()?;
            let data: serde_json::Value = serde_json::from_slice(&info.stdout)?;
            for p in data["paths"]["runtimeLibraryPaths"]
                .as_array()
                .ok_or("missing Swift runtime search paths")?
            {
                args.push(format!("-L{}", p.as_str().ok_or("invalid Swift runtime path")?));
            }
            args.push("-lswiftCore".into());
        }
        if !plan.target.minimum_os.is_empty() {
            args.push(format!("-mmacosx-version-min={}", plan.target.minimum_os));
        }
        args.extend(self.libraries.iter().cloned());
        go::ldflags(&args)
    }
    pub(super) fn publish(
        &mut self,
        plan: &Plan,
        dir: &Path,
        lto: &str,
        opt: &Options,
        private: Option<&Path>,
        go: Option<&go::Group>,
    ) -> Result<PathBuf> {
        let bin = self.kind == "bin";
        let folder = dir.join(if bin { "bin" } else { "lib" });
        let client = plan.client.as_ref();
        let name = plan.name;
        let output = folder.join(match (self.kind.as_str(), client) {
            (_, Some(client)) => client.library(name),
            ("bin", _) => format!("{name}{}", env::consts::EXE_SUFFIX),
            ("staticlib", _) => format!("lib{name}.a"),
            _ => format!("lib{name}{}", env::consts::DLL_SUFFIX),
        });
        let tmp = if client.is_some() {
            PrivateDir::new_in(dir, "link")?
        } else {
            fs::create_dir_all(&folder)?;
            PrivateDir::new_in(&folder, "link")?
        };
        let staged = tmp.path().join("bin");
        let (publish, out) = if client.is_some() {
            fs::create_dir(&staged)?;
            (&staged, staged.as_path())
        } else {
            (&folder, tmp.path())
        };
        let path = out.join(output.file_name().unwrap());
        self.require_inline.clone_from(&opt.require_inline);
        if !opt.require_inline.is_empty() && lto == "off" {
            return Err("--require-inline requires native LTO".into());
        }
        if let Some(package) = &self.blood_package {
            // Keep the official package driver in charge of the entire
            // build. Publish only after forge blood verifies its link.
            let mut cmd = Command::new(&self.program);
            cmd.current_dir(package.parent().unwrap())
                .env("BLOOD_JOBS", opt.jobs.to_string())
                .args(["blood", "--forge-mode=forge"]);
            if opt.explain {
                cmd.arg("--forge-explain");
            }
            if opt.no_store {
                cmd.env("FORGE_STORE", tmp.path().join("store"));
            }
            cmd.args(["build", if opt.release { "--release" } else { "--dev" }]);
            self.arguments = strings(&cmd.get_args().map(OsString::from).collect::<Vec<_>>())?;
            // Keep the program's stdout separate from build diagnostics.
            cmd.stdout(std::process::Stdio::from(std::io::stderr()));
            checked(cmd.arg("-o").arg(&path))?;
            if opt.check {
                return Ok(dir.to_owned());
            }
            self.blood_image = Some(blake3::hash(&fs::read(&path)?).to_hex().to_string());
        } else if let Some(group) = go {
            let flags = self.go_flags(plan, dir)?;
            self.arguments = group.build(&path, opt, private, Some(&flags), 1)?;
            if !bin {
                self.verify_exports(&path)?
            }
            if opt.check {
                return Ok(dir.to_owned());
            }
            self.program = env::current_exe()?;
            self.go_image = Some(blake3::hash(&fs::read(&path)?).to_hex().to_string());
        } else if self.kind == "staticlib" {
            archive(&self.objects, &path)?;
        } else {
            let mut fused = false;
            if lto != "off" {
                let root = private
                    .map(Path::to_owned)
                    .unwrap_or_else(|| store::Store::resolve_root(dir).path);
                let scratch = PrivateDir::new_in(tmp.path(), "lto")?;
                match self.fuse(&path, &output, &plan.target, scratch.path(), &root, lto == "required") {
                    Ok(()) => {
                        for site in &opt.require_inline {
                            check_inline(site, plan, &scratch.path().join("native"), &path, self)?;
                        }
                        fused = true;
                    }
                    Err(e) if lto == "required" || !opt.require_inline.is_empty() => {
                        return Err(format!("required native LTO: {e}").into());
                    }
                    Err(e) => {
                        eprintln!("hub: native LTO fallback to {}: {e}", self.program.display());
                        self.lto = format!("native: {e}");
                        for body in self.bodies.iter_mut().filter(|b| b.ir) {
                            body.reason = Some(e.to_string());
                        }
                    }
                }
            }
            if !fused {
                checked(&mut self.command(&path))?;
            }
            if !bin || client.is_some() {
                self.verify_exports(&path)?;
            }
        }
        let entry = if let Some(client) = client {
            let (entry, digest) = client.stage(plan, &staged, opt.check)?;
            if opt.check {
                return Ok(dir.to_owned());
            }
            self.client_digest = Some(digest);
            Some(entry)
        } else {
            None
        };
        for public in &plan.product.public {
            let i = &plan.interfaces[public];
            write(
                &folder.join(format!("{public}.h")),
                if self.kind == "staticlib" {
                    i.generate(Language::C, Side::Import)
                } else {
                    i.shared_header()
                },
            )?;
            write(&folder.join(format!("{public}.forge-iface.json")), i.json())?;
        }
        // Keep the published plan independent of the private staging path.
        if let Some(args) = &mut self.native {
            for a in args {
                if Path::new(a) == path {
                    *a = output.to_string_lossy().into_owned();
                }
            }
        }
        if go.is_none() {
            self.arguments
                .extend(["-o".into(), output.to_string_lossy().into_owned()]);
        } else {
            for arg in &mut self.arguments {
                if Path::new(arg) == path {
                    *arg = output.to_string_lossy().into_owned();
                }
            }
        }
        let mut key = Hasher::derive_key("forge hub link v2");
        key.field(serde_json::to_vec(&self)?);
        self.key = key.hex();
        if opt.explain {
            eprintln!("hub link {name} key={} (resolve native libraries)", self.key);
        }
        write(&publish.join("link.json"), serde_json::to_vec_pretty(&self)?)?;
        if let Some(entry) = entry {
            // Publish the full set together. Removed dependencies must not
            // leave importable bindings or a stale native image behind.
            let previous = tmp.path().join("previous");
            if folder.exists() {
                fs::rename(&folder, &previous)?;
            }
            if let Err(e) = fs::rename(&staged, &folder) {
                if previous.exists() {
                    fs::rename(previous, &folder)?;
                }
                return Err(e.into());
            }
            return Ok(folder.join(entry));
        }
        fs::rename(path, &output)?;
        Ok(output)
    }
}

/// A deliberately narrow proof for a retained, straight-line caller.
/// Compare the actual unmerged image with the final code, at identical -O.
/// A missing caller, ambiguous overload or residual transfer is inconclusive.
fn check_inline(site: &str, plan: &Plan, reference: &Path, optimized: &Path, link: &LinkPlan) -> Result<()> {
    let (caller, callee) = site.split_once('=').ok_or("expected module.caller=module.callee")?;
    let (client, name) = caller.split_once('.').ok_or("missing caller module")?;
    let (provider, function) = callee.split_once('.').ok_or("missing callee module")?;
    let symbol = &plan
        .interfaces
        .get(provider)
        .and_then(|i| i.lowered.get(function))
        .ok_or("unknown inline target")?
        .symbol;
    let entry = plan.product.entry.as_deref() == Some(client);
    let module = format!("fh1_{client}");
    let prefix = format!("_$s{}{module}{}{name}", module.len(), name.len());
    if link.lto == "imported"
        && !link.edges.iter().any(|e| {
            e.status == "imported"
                && e.module == client
                && e.provider == provider
                && e.callee == *symbol
                && (e.caller.starts_with(&prefix[1..]) || entry && e.caller == name)
        })
    {
        return Err(format!("could not prove imported site {site}").into());
    }
    if link.lto != "imported" {
        // A link may optimize unrelated objects or only one member of a
        // Rust archive. Check the original definitions of both endpoints.
        let joined = |module: &str, matches: &dyn Fn(&str) -> bool| {
            link.bodies.iter().any(|b| {
                b.status == "merged"
                    && (b.module == module || b.language == "rust")
                    && link.definitions.get(&b.path).is_some_and(|defs| defs.iter().any(|n| matches(n)))
            })
        };
        if link.lto != "fused"
            || !joined(client, &|n| n.starts_with(&prefix[1..]) || entry && n == name)
            || !joined(provider, &|n| n == symbol)
        {
            return Err(format!("could not prove inline participants for {site}").into());
        }
    }
    let darwin = cfg!(target_os = "macos");
    let plain = if darwin { format!("_{name}:") } else { format!(" <{name}>:") };
    let body = |file: &Path| -> Result<String> {
        let out = if darwin {
            Command::new("otool").arg("-tvV").arg(file).output()?
        } else {
            Command::new("objdump").args(["-d", "--no-show-raw-insn"]).arg(file).output()?
        };
        if !out.status.success() {
            return Err("could not disassemble the linked image".into());
        }
        let text = std::str::from_utf8(&out.stdout)?;
        let mut lines = text.lines();
        let label = |s: &&str| if darwin {
            (s.starts_with(&prefix) && s.ends_with(':')) || (entry && **s == plain)
        } else { entry && s.ends_with(&plain) };
        lines
            .find(label)
            .ok_or_else(|| format!("no retained caller {caller}"))?;
        let instructions = lines
            .by_ref()
            .take_while(|l| !l.ends_with(':'))
            .collect::<Vec<_>>()
            .join("\n");
        if text.lines().filter(label).count() != 1 {
            return Err(format!("ambiguous caller {caller}").into());
        }
        Ok(instructions)
    };
    let before = body(reference)?;
    let after = body(optimized)?;
    let call = before.lines().any(|line| {
        line.contains(symbol)
            && line
                .split_whitespace()
                .nth(1)
                .is_some_and(|op| matches!(op, "bl" | "b") || op.starts_with("call") || op.starts_with("jmp"))
    });
    if !call || after.contains(symbol) || !straight_line_return(&after) {
        return Err(format!("could not prove inline site {site}").into());
    }
    Ok(())
}

fn straight_line_return(body: &str) -> bool {
    let mut returned = false;
    let mut code = false;
    for line in body.lines() {
        let mut words = line.split_whitespace().skip(1);
        let Some(op) = words.next() else { continue };
        if returned {
            // Mach-O symbols have no size. Alignment can be disassembled
            // as NOPs or zero words up to the next label.
            if !(op == "nop" || op == "udf" && matches!(words.next(), Some("#0" | "#0x0"))) {
                return false;
            }
        } else if op.starts_with("ret") {
            returned = true;
        } else if op.starts_with(['b', 'j']) || op.starts_with("call") || op.starts_with("cb") || op.starts_with("tb") {
            return false;
        } else {
            code = true;
        }
    }
    code && returned
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zig_links_ntdll_with_a_windows_gnu_driver() {
        for triple in ["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"] {
            let win = Target::new(triple, 64);
            for driver in ["bin/gcc.exe", "x86_64-w64-mingw32-g++", "clang-23.exe", "cc"] {
                assert_eq!(zig_runtime_library(&win, Path::new(driver)), Some("-lntdll"));
            }
            for driver in ["cl.exe", "clang-cl.exe", "link.exe"] {
                assert_eq!(zig_runtime_library(&win, Path::new(driver)), None);
            }
        }
        let linux = Target::new("x86_64-unknown-linux-gnu", 64);
        assert_eq!(zig_runtime_library(&linux, Path::new("gcc")), None);
    }

    #[test]
    fn inline_proof_accepts_only_alignment_after_return() {
        let body = "1000 add w0, w0, #1\n1004 ret";
        assert!(straight_line_return(&format!(
            "{body}\n1008 udf #0\n100c nop\n1010 udf #0x0"
        )));
        for op in ["udf #1", "bl other", "ret", "add w0, w0, #1"] {
            assert!(!straight_line_return(&format!("{body}\n1008 {op}")));
        }
        assert!(!straight_line_return("1000 bl callee\n1004 ret\n1008 nop"));
        assert!(!straight_line_return("1000 add w0, w0, #1\n1004 nop"));
    }

    #[test]
    fn swift_link_is_ordered_and_conservative() {
        let objects = [PathBuf::from("a b.o"), PathBuf::from("lib.a")];
        let read = |s: &str| swift_link(s, &objects, Path::new("out"));
        let command = "/tool/clang 'a b.o' lib.a --sysroot '/x y' --target=arm64-apple-macosx14.0 -L a -L b -lswiftCore -Xlinker -rpath -Xlinker @executable_path -o out";
        let args = read(command).unwrap();
        assert_eq!(&args[1..5], ["a b.o", "lib.a", "--sysroot", "/x y"]);
        assert_eq!(&args[6..11], ["-L", "a", "-L", "b", "-lswiftCore"]);
        assert!(args.contains(&String::from("@executable_path")));
        assert!(read(&format!("{command} -dynamiclib -Xlinker -undefined -Xlinker dynamic_lookup")).is_ok());
        for bad in [
            "-unknown",
            "-Xlinker -ObjC",
            "-Xlinker -undefined -Xlinker suppress",
            "-Xlinker --wrap",
            "@link.rsp",
            "-frontend",
            "-flto",
            "\n/tool/clang -c main.swift",
        ] {
            assert!(read(&format!("{command} {bad}")).is_err(), "{bad}");
        }
        assert!(read(&command.replace("'a b.o' lib.a", "lib.a 'a b.o'")).is_err());
    }
}
