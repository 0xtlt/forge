use super::cache::{Cache, Driver, write};
use super::link::LinkPlan;
use super::*;
use crate::{ir_front_end::program, private_tmp::PrivateDir};
use std::fmt::Write as _;

#[derive(Default)]
pub(super) struct Composition {
    pub archive: Option<PathBuf>,
    pub libraries: Vec<String>,
    #[cfg(unix)]
    pub index: Option<rust_lto::Artifact>,
}

#[derive(Clone)]
struct Build<'a> {
    base: &'a Path,
    dir: PathBuf,
    cache: &'a Cache,
    release: bool,
    project: &'a Project,
    lto: &'a str,
    require_rust_ir: bool,
    private_store: Option<&'a PrivateDir>,
    plan: &'a Plan<'a>,
    objects: Vec<PathBuf>,
    native: BTreeMap<PathBuf, String>,
    rust: Vec<(String, PathBuf)>,
    blood_archives: Vec<(PathBuf, Vec<String>)>,
    roots: Vec<String>,
    companions: Vec<PathBuf>,
}

// Keep release cfg(target_feature) aligned with rustc's host defaults.
pub(super) const RUST_CPU: &str = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    "apple-m1"
} else {
    "generic"
};

pub(super) fn compiler(name: &str, key: &str) -> Command {
    let asked = env::var(key).ok();
    let path = if cfg!(windows) && asked.is_none() && name == "cc" {
        ["gcc", "clang", "cc"]
            .into_iter()
            .map(|n| program(n, None))
            .find(|p| p.is_file())
            .unwrap_or_else(|| "cc".into())
    } else {
        program(name, asked.as_deref())
    };
    Command::new(if name == "rustc" {
        crate::front::standalone_rustc(path)
    } else {
        path
    })
}
pub(super) fn checked(cmd: &mut Command) -> Result<()> {
    let status = jobs::status(cmd).map_err(|e| format!("{cmd:?}: {e}"))?;
    if !status.success() {
        return Err(format!("{cmd:?} failed ({status})").into());
    }
    Ok(())
}
// Both C includes and the Zig dependency scanner require plain path
// literals. Windows accepts forward slashes and these need no escaping.
fn source_path(path: &Path) -> Result<String> {
    let s = path.to_str().ok_or("expected UTF-8 path")?;
    let s = if cfg!(windows) {
        s.replace('\\', "/")
    } else {
        s.to_owned()
    };
    if s.contains(['"', '\n', '\r', '\\']) {
        return Err(format!("invalid include path {s:?}").into());
    }
    Ok(s)
}
fn clang_language(m: &Module) -> Language {
    match m.lang.as_str() {
        "cpp" => Language::Cpp,
        "objc" => Language::ObjC,
        "objcpp" => Language::ObjCpp,
        _ => Language::C,
    }
}
// Hub C++ providers are free functions. In the Itanium ABI their symbols
// start with _Z followed by the byte length and the unqualified name.
fn cpp_function_name(symbol: &str) -> Option<&str> {
    let encoded = symbol.strip_prefix("_Z")?;
    let digits = encoded.find(|c: char| !c.is_ascii_digit())?;
    let (length, rest) = encoded.split_at(digits);
    rest.get(..length.parse::<usize>().ok()?)
}

impl Build<'_> {
    fn command(&self, driver: Driver) -> Command {
        let mut c = match driver {
            Driver::C => compiler("cc", "CC"),
            Driver::Cxx => compiler("c++", "CXX"),
            Driver::Swift => compiler("swiftc", "FORGE_SWIFT_BIN"),
            Driver::Zig => compiler("zig", "FORGE_ZIG_BIN"),
            _ => compiler("rustc", "RUSTC"),
        };
        if !self.plan.target.minimum_os.is_empty() {
            c.env("MACOSX_DEPLOYMENT_TARGET", &self.plan.target.minimum_os);
        }
        c
    }
    fn frontend(&self, driver: Driver) -> Result<Command> {
        self.wrap(driver, self.command(driver))
    }
    fn wrap(&self, driver: Driver, cmd: Command) -> Result<Command> {
        if self.lto == "off" || cfg!(windows) {
            return Ok(cmd);
        }
        let mut forge = Command::new(env::current_exe()?);
        let name = match driver {
            Driver::Zig => "zig",
            Driver::Swift => "swiftc",
            Driver::C => "cc",
            Driver::Cxx => "c++",
            _ => unreachable!(),
        };
        forge
            .arg(name)
            .arg("--forge-mode=forge")
            .arg("--forge-explain")
            .arg(format!(
                "--forge-frontend={}",
                cmd.get_program().to_str().ok_or("compiler path is not UTF-8")?
            ));
        if matches!(driver, Driver::C | Driver::Cxx) {
            forge.arg("--forge-lto=on");
        }
        if let Some(dir) = &self.private_store {
            forge.env("FORGE_STORE", dir.path());
        }
        for (k, v) in cmd.get_envs() {
            if let Some(v) = v {
                forge.env(k, v);
            }
        }
        Ok(forge)
    }
    fn swift(&self) -> Result<Command> {
        let mut cmd = self.frontend(Driver::Swift)?;
        super::link::swift_target(&mut cmd, &self.plan.target)?;
        Ok(cmd)
    }
    // Keep the relocation in the same object as the client, including
    // each individual translation unit of a multi-source C module.
    fn client_guard(&mut self, lang: Language, label: &str, imports: &[&Interface]) -> String {
        if imports.is_empty() {
            return String::new();
        }
        let target = self.plan.name;
        let (module, unit) = label.split_once('.').unwrap_or((label, "root"));
        let name = format!("fh1_guard_{}_{target}_{}_{module}_{unit}", target.len(), module.len());
        let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
        self.roots.push(format!("-Wl,-u,{prefix}{name}"));
        guard(lang, &name, imports)
    }
    fn c(&mut self, label: &str, path: &Path, dir: &Path, headers: &[PathBuf], imports: &[&Interface]) -> Result<()> {
        let (driver, cmd, inputs) = self.c_command(label, path, dir, headers, imports)?;
        let dest = self.dir.join(format!("obj/{label}.o"));
        let name = label.split('.').next().unwrap();
        let lang = self.project.modules[name].lang.as_str();
        let objc = matches!(lang, "objc" | "objcpp")
            && cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && self.plan.product.kind == "bin";
        if (lang == "cpp" || objc) && self.lto != "off" && !cfg!(windows) && !label.ends_with(".contract")
            && let Some(interface) = self.plan.interfaces.get(name)
            && env::var_os("FORGE_NATIVE_CACHE").as_deref() != Some(std::ffi::OsStr::new("0"))
        {
            let leaf = super::leaf::Leaf {
                frontend: &mut self.frontend(driver)?,
                lang,
                interface,
                required: self.lto == "required",
            };
            if let Some(why) = self.cache.leaf(label, driver, cmd, &inputs, &dest, leaf)? {
                jobs::note(format_args!("hub: {label} stays native: {why}"));
                self.native.insert(dest.clone(), why);
            }
        } else {
            self.cache.run(label, driver, cmd, &inputs, &dest)?;
        }
        self.objects.push(dest);
        Ok(())
    }

    fn c_command(&mut self, label: &str, path: &Path, dir: &Path, headers: &[PathBuf], imports: &[&Interface])
        -> Result<(Driver, Command, Vec<PathBuf>)>
    {
        let name = label.split('.').next().unwrap();
        let module = &self.project.modules[name];
        let lang = if label.ends_with(".ownership.contract") && path.extension().is_some_and(|x| x == "m") {
            Language::ObjC
        } else if label.ends_with(".contract") {
            Language::C
        } else {
            clang_language(module)
        };
        let cpp = matches!(lang, Language::Cpp | Language::ObjCpp);
        let driver = if cpp { Driver::Cxx } else { Driver::C };
        // An entry without exports consumes the other modules' IR. Its
        // template definitions go through the ordinary linker resolution
        // checks, never through admission as a stateless provider.
        let cpp_caller = lang == Language::Cpp && !imports.is_empty() && !self.plan.interfaces.contains_key(name);
        let mut cmd = if (lang == Language::C || cpp_caller) && !label.ends_with(".contract") {
            self.frontend(driver)?
        } else {
            self.command(driver)
        };
        if cpp {
            cmd.arg(format!("-std={}", module.standard.as_deref().unwrap_or("c++23")));
        } else {
            cmd.args([
                "-std=c11",
                "-Werror=incompatible-pointer-types",
                "-Werror=implicit-function-declaration",
            ]);
        }
        if matches!(lang, Language::ObjC | Language::ObjCpp) {
            cmd.args(["-fobjc-arc", "-fobjc-arc-exceptions", "-fobjc-exceptions"]);
            // Objective-C class lookup is process-wide even for hidden symbols.
            let hub = &self.project.hub;
            cmd.arg(format!(
                "-DFH1Owner=FH1Owner_{}_{}_v{}_{}",
                hub.package.len(),
                hub.package,
                hub.major,
                self.plan.name
            ));
        }
        if !cfg!(windows) {
            cmd.arg("-fPIC");
        }
        cmd.args(["-c", "-I"])
            .arg(dir)
            .arg(if self.release { "-O2" } else { "-O0" });
        let mut inputs = headers.to_vec();
        if !imports.is_empty() {
            let guard = dir.join(format!("{label}.guard.h"));
            write(&guard, self.client_guard(lang, label, imports))?;
            inputs.push(guard);
        }
        for header in &inputs {
            cmd.arg("-include").arg(header);
        }
        cmd.arg(path);
        inputs.push(path.to_owned());
        Ok((driver, cmd, inputs))
    }
    fn rustc(&self, driver: Driver) -> Command {
        let mut cmd = self.command(driver);
        cmd.args([
            "--edition=2021",
            "-Cpanic=abort",
            "-Ccodegen-units=1",
            if self.release { "-Copt-level=3" } else { "-Copt-level=0" },
        ]);
        cmd
    }
    fn module(&mut self, n: &str, m: &Module, active: usize) -> Result<()> {
        let dir = self.dir.join("gen").join(n);
        fs::create_dir_all(&dir)?;
        let own = self.plan.interfaces.get(n);
        let entry = self.plan.product.entry.as_deref() == Some(n);
        let imports: Vec<_> = m.deps.iter().map(|d| &self.plan.interfaces[d]).collect();
        if let Some(i) = own {
            write(&self.dir.join(format!("iface/{n}.forge-iface.json")), i.json())?;
            let support = dir.join("contract.c");
            write(&support, i.support())?;
            self.c(&format!("{n}.contract"), &support, &dir, &[], &[])?;
        }
        let mut inputs = vec![];
        let mut generated = |file: &str, body: String| -> Result<PathBuf> {
            let path = dir.join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            write(&path, body)?;
            inputs.push(path.clone());
            Ok(path)
        };
        let bindings = Bindings::new(&imports, own);
        match m.lang.as_str() {
            "go" => {}
            "blood" => {
                let guard_name = (!imports.is_empty()).then(|| {
                    let target = self.plan.name;
                    let name = format!("fh1_guard_{}_{target}_{}_{n}_root", target.len(), n.len());
                    let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
                    self.roots.push(format!("-Wl,-u,{prefix}{name}"));
                    name
                });
                let staged = blood::stage(
                    self.project,
                    self.plan,
                    self.base,
                    &dir,
                    n,
                    &bindings,
                    &imports,
                    own,
                    entry,
                    guard_name.as_deref(),
                )?;
                let mut cmd = Command::new(env::current_exe()?);
                let cores = std::thread::available_parallelism().map_or(1, usize::from);
                let blood_jobs = (cores / active).max(1);
                cmd.current_dir(&staged.workspace_dir)
                    .args(["blood", "--forge-mode=forge"]);
                if let Some(store) = &self.private_store {
                    cmd.env("FORGE_STORE", store.path());
                }
                if !self.plan.target.minimum_os.is_empty() {
                    cmd.env("MACOSX_DEPLOYMENT_TARGET", &self.plan.target.minimum_os);
                }
                cmd.args([
                    "build",
                    "hub_bridge",
                    if self.release { "--release" } else { "--dev" },
                    "--emit",
                    "staticlib",
                    "--rt-prefix",
                    &staged.rt_prefix,
                ]);
                let archive = self.dir.join(format!("obj/lib{n}.blood.a"));
                self.cache.run(
                    n,
                    Driver::Blood {
                        cacheable: staged.cacheable,
                        jobs: blood_jobs,
                    },
                    cmd,
                    &staged.files,
                    &archive,
                )?;
                // Compile C relay/launcher before pushing the archive so ELF linkers
                // see the undefined references before scanning `lib<n>.blood.a`.
                if let Some(relay) = staged.relay_source {
                    let path = dir.join("relay.c");
                    write(&path, relay)?;
                    self.c(&format!("{n}.blood.relay.contract"), &path, &dir, &[], &[])?;
                }
                if let Some(launcher) = staged.entry_source {
                    let path = dir.join("entry.c");
                    write(&path, launcher)?;
                    self.c(&format!("{n}.blood.entry.contract"), &path, &dir, &[], &[])?;
                }
                self.blood_archives.push((archive.clone(), staged.expected_symbols));
                self.objects.push(archive);
            }
            "swift" => {
                let mut bridge = String::new();
                let mut swift = self.client_guard(Language::Swift, n, &imports);
                swift.push_str(bindings.ownership(Language::Swift));
                for i in &imports {
                    writeln!(bridge, "extern const unsigned char {};", i.sentinel)?;
                    bridge.push_str(&i.generate(Language::C, Side::Import));
                    swift.push_str(&bindings.generate(i, Language::Swift, Side::Import));
                }
                if let Some(i) = own {
                    bridge.push_str(&i.c_types());
                    swift.push_str(&bindings.generate(i, Language::Swift, Side::Export));
                }
                let header = generated("Imports.h", bridge)?;
                let bindings = generated("Imports.swift", swift)?;
                let mut cmd = self.swift()?;
                cmd.args([
                    "-wmo",
                    "-c",
                    "-module-name",
                    &format!("fh1_{n}"),
                    if self.release { "-O" } else { "-Onone" },
                ]);
                if !entry {
                    cmd.arg("-parse-as-library");
                }
                cmd.arg("-import-objc-header").arg(header).arg(bindings);
                for source in &m.sources {
                    let path = self.base.join(source);
                    cmd.arg(&path);
                    inputs.push(path);
                }
                let dest = self.dir.join(format!("obj/{n}.o"));
                self.cache.run(n, Driver::Swift, cmd, &inputs, &dest)?;
                self.objects.push(dest);
            }
            "c" | "cpp" | "objc" | "objcpp" => {
                let lang = clang_language(m);
                let ext = match lang {
                    Language::Cpp => "cpp",
                    Language::ObjC => "m",
                    Language::ObjCpp => "mm",
                    _ => "c",
                };
                let include_dir = dir.join("forge");
                fs::create_dir_all(&include_dir)?;
                let mut headers = vec![];
                for i in &imports {
                    let name = match lang {
                        Language::Cpp => format!("forge/{}.hpp", i.module()),
                        Language::ObjC | Language::ObjCpp => format!("Forge{}.h", title(i.module())),
                        _ => format!("forge/{}.h", i.module()),
                    };
                    headers.push(generated(&name, i.generate(lang, Side::Import))?);
                }
                // A removed dependency or a change of dialect must not
                // leave an importable header behind.
                for file in fs::read_dir(&include_dir)?.chain(fs::read_dir(&dir)?) {
                    let path = file?.path();
                    let import = path.parent() == Some(&include_dir)
                        || path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("Forge"));
                    if import
                        && path.extension().is_some_and(|ext| ext == "h" || ext == "hpp")
                        && !headers.contains(&path)
                    {
                        fs::remove_file(path)?;
                    }
                }
                if let Some(i) = own {
                    headers.push(generated(
                        "exports.h",
                        if lang == Language::C {
                            i.c_types()
                        } else {
                            i.native_types(lang)
                        },
                    )?);
                    let source = self.base.join(m.header.as_ref().unwrap_or(&m.sources[0]));
                    let include = format!("#include \"{}\"\n", source_path(&source)?);
                    let shim = generated(&format!("export.{ext}"), include + &i.generate(lang, Side::Export))?;
                    self.c(n, &shim, &dir, &headers, &imports)?;
                    if m.header.is_none() {
                        return Ok(());
                    }
                    headers.push(source);
                }
                #[cfg(target_os = "macos")]
                let mut cpp = Vec::new();
                for (j, p) in m.sources.iter().enumerate() {
                    let label = if j == 0 && own.is_none() {
                        n.into()
                    } else {
                        format!("{n}.{j}")
                    };
                    let path = self.base.join(p);
                    #[cfg(target_os = "macos")]
                    if lang == Language::Cpp && self.release && headers.is_empty() && imports.is_empty() && m.sources.len() > 1 {
                        let (_, cmd, _) = self.c_command(&label, &path, &dir, &headers, &imports)?;
                        let dest = self.dir.join(format!("obj/{label}.o"));
                        self.objects.push(dest.clone());
                        cpp.push(super::cache::CppUnit { label, cmd, path, dest });
                        continue;
                    }
                    self.c(&label, &path, &dir, &headers, &imports)?
                }
                #[cfg(target_os = "macos")]
                if !cpp.is_empty() {
                    self.cache.cpp_group(cpp)?;
                }
            }
            "rust" => {
                let mut text = self.client_guard(Language::Rust, n, &imports);
                // Only generated child modules can access raw owner fields.
                text.push_str("#[allow(dead_code, non_camel_case_types)] mod fh1_bindings {\n");
                text.push_str(bindings.ownership(Language::Rust));
                for i in &imports {
                    let dep = i.module();
                    generated(
                        &format!("fh1_bindings/{dep}.rs"),
                        bindings.generate(i, Language::Rust, Side::Import),
                    )?;
                    writeln!(text, "pub mod {dep};")?;
                }
                if let Some(i) = own {
                    generated(
                        "fh1_bindings/exports.rs",
                        bindings.generate(i, Language::Rust, Side::Export),
                    )?;
                    text.push_str("pub mod exports;\n");
                }
                text.push_str("}\n");
                for i in &imports {
                    writeln!(text, "pub use fh1_bindings::{};", i.module())?;
                }
                if own.is_some() {
                    text.push_str("pub use fh1_bindings::exports;\n");
                }
                let src = self.base.join(m.root.as_ref().unwrap());
                if entry {
                    writeln!(
                        text,
                        r#"mod implementation {{
    include!({src:?});
    #[unsafe(export_name="fh1_start_{n}")]
    pub fn fh1_start() -> std::process::ExitCode {{
        std::process::Termination::report(main())
    }}
}}
pub use implementation::fh1_start;"#
                    )?;
                } else {
                    writeln!(text, "#[path={src:?}] mod implementation;")?
                }
                let root = generated("lib.rs", text)?;
                inputs.push(src);
                let name = format!("fh1_module_{n}");
                let dest = self.dir.join(format!("obj/lib{name}.rlib"));
                let mut cmd = self.rustc(Driver::Rust);
                cmd.args(["--crate-type=rlib", "--crate-name", &name]).arg(root);
                let native_root = self.plan.product.entry.as_ref()
                    .is_none_or(|e| self.project.modules[e].lang != "rust");
                let capture = native_root || entry && m.deps.iter().any(|dep| self.project.modules[dep].lang == "cpp");
                let indexed = cfg!(all(
                    target_arch = "aarch64",
                    any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))
                ));
                if capture && self.lto != "off" && !indexed {
                    let why = "native Rust member LTO requires arm64 macOS or GNU/Linux";
                    if self.lto == "required" {
                        return Err(why.into());
                    }
                    jobs::note(format_args!("hub: {n} stays native: {why}"));
                }
                let driver = if self.lto != "off" && capture && indexed {
                    cmd.arg(format!("-Ctarget-cpu={RUST_CPU}")).args([
                        "-Cembed-bitcode=no",
                        "-Crelocation-model=pic",
                        "-Ccode-model=small",
                        "-Cforce-unwind-tables=yes",
                    ]);
                    Driver::RustIr { required: self.require_rust_ir }
                } else {
                    Driver::Rust
                };
                self.companions.extend(self.cache.run(n, driver, cmd, &inputs, &dest)?);
                // musl does not pass argv to Rust's glibc initializer. Let
                // rustc emit the entry that calls lang_start, and keep the
                // standard library in the single shared runtime archive.
                if entry && cfg!(target_env = "musl") {
                    let main = dir.join("main.rs");
                    write(&main, format!("fn main() -> std::process::ExitCode {{ {name}::fh1_start() }}\n"))?;
                    let mut cmd = self.rustc(Driver::RustEntry);
                    cmd.args(["--crate-type=bin", "--crate-name=fh1_entry", "--extern"])
                        .arg(format!("{name}={}", dest.display()))
                        .arg(&main);
                    let obj = self.dir.join(format!("obj/{n}.entry.o"));
                    self.cache.run("rust-entry", Driver::RustEntry, cmd, &[main, dest.clone()], &obj)?;
                    self.objects.push(obj);
                }
                self.rust.push((name, dest))
            }
            "zig" => {
                let mut text = self.client_guard(Language::Zig, n, &imports);
                if m.zig_allocator {
                    let sdk = bundled_str!("crates/forge-allocator-abi/include/forge_alloc.zig");
                    generated("forge_alloc.zig", sdk.into())?;
                    text.push_str("pub const forge_alloc = @import(\"forge_alloc.zig\");\n");
                }
                let ownership = bindings.ownership(Language::Zig);
                if !ownership.is_empty() {
                    generated("fh1_ownership.zig", ownership.into())?;
                    text.push_str("pub const fh1_ownership = @import(\"fh1_ownership.zig\");\n");
                }
                let src = self.base.join(m.root.as_ref().unwrap());
                let rel = src.strip_prefix(self.base)?;
                if rel.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
                    return Err("Zig root must be inside the Hub project".into());
                }
                let mut virtual_paths = vec![];
                for i in &imports {
                    let dep = i.module();
                    let import = rel.parent().unwrap().join(format!("forge/{dep}.zig"));
                    virtual_paths.push(self.base.join(&import));
                    let path = Path::new("src").join(import);
                    generated(
                        path.to_str().ok_or("invalid Zig import")?,
                        bindings.generate(i, Language::Zig, Side::Import),
                    )?;
                    writeln!(text, "pub const {dep} = @import({:?});", source_path(&path)?)?;
                }
                if let Some(i) = own {
                    text.push_str(&bindings.generate(i, Language::Zig, Side::Export))
                }
                for p in crate::forge_zig::module_files_except(&src, &virtual_paths)?.keys() {
                    let rel = p
                        .strip_prefix(self.base)
                        .map_err(|_| "Zig source must be inside the Hub project")?;
                    let copy = dir.join("src").join(rel);
                    fs::create_dir_all(copy.parent().unwrap())?;
                    write(&copy, fs::read(p)?)?;
                }
                writeln!(
                    text,
                    "pub const implementation = @import({:?});",
                    source_path(&Path::new("src").join(rel))?
                )?;
                if entry {
                    text.push_str("pub const main = implementation.main;\n")
                }
                let root = generated("root.zig", text)?;
                let files = crate::forge_zig::module_files(&root)?.into_keys().collect::<Vec<_>>();
                let mut cmd = self.command(Driver::Zig);
                let modern = crate::forge_zig::probes::modern(&mut self.command(Driver::Zig))?;
                cmd.args(["build-obj", "-lc", "-mcpu=baseline", "-j1"]);
                if !cfg!(windows) {
                    cmd.arg("-fPIC");
                }
                if !self.plan.target.minimum_os.is_empty() {
                    const ARCH: &str = std::env::consts::ARCH;
                    cmd.arg("-target")
                        .arg(format!("{ARCH}-macos.{}", self.plan.target.minimum_os));
                }
                if self.release {
                    cmd.arg(if modern { "-Osafe" } else { "-OReleaseSafe" });
                }
                let probe = crate::forge_zig::probes::hub(&cmd);
                let compiler = || probe.as_ref().map_or_else(|| self.command(Driver::Zig), |p| p.command(&cmd));
                let mut frontend = self.wrap(Driver::Zig, compiler())?;
                // Go force-loads every native object. Give compiler-rt a single
                // owner even when the modules are compiled without LTO.
                let dest = self.dir.join("obj/compiler-rt.o");
                if self.plan.order.iter().find(|name| self.project.modules[*name].lang == "zig").is_some_and(|first| first == n) {
                    let runtime = self.dir.join("gen/compiler-rt.zig");
                    write(&runtime, include_str!("compiler-rt.zig"))?;
                    let mut rt = compiler();
                    rt.args(cmd.get_args())
                        .arg("-fcompiler-rt")
                        .arg(&runtime);
                    self.cache.zig("compiler-rt", rt, &[runtime], &dest, probe.as_ref())?;
                    self.objects.push(dest);
                }
                frontend.args(cmd.get_args()).arg("-fno-compiler-rt").arg(root);
                if self.lto != "off" && let Some(probe) = &probe {
                    probe.share(&mut frontend);
                }
                let dest = self.dir.join(format!("obj/{n}.o"));
                self.cache.zig(n, frontend, &files, &dest, probe.as_ref())?;
                self.objects.push(dest)
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn go_group(&mut self, g: &go::Group, opt: &Options, active: usize) -> Result<()> {
        let dir = self.dir.join("gen/go-work");
        if !g.external {
            let tmp = PrivateDir::new_in(&dir, "group")?;
            g.build(
                &tmp.path().join("group.a"),
                opt,
                self.private_store.map(PrivateDir::path),
                None,
                active,
            )?;
            write(&dir.join("group.h"), fs::read(tmp.path().join("group.h"))?)?;
            fs::rename(tmp.path().join("group.a"), self.dir.join("obj/group.a"))?;
        }
        for n in &self.plan.order {
            let module = &self.project.modules[n];
            if module.lang != "go" {
                continue;
            }
            for d in &module.deps {
                if self.project.modules[d].lang != "go" {
                    let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
                    self.roots.push(format!("-Wl,-u,{prefix}fh1_go_guard_{d}"));
                }
            }
            if let Some(i) = self.plan.interfaces.get(n) {
                let path = dir.join(format!("{n}.relay.c"));
                write(&path, i.go_relay(!g.external))?;
                self.c(&format!("{n}.relay.contract"), &path, &dir, &[], &[])?;
            }
        }
        Ok(())
    }

    fn append(&mut self, part: Self) {
        self.objects.extend(part.objects);
        self.native.extend(part.native);
        self.rust.extend(part.rust);
        self.blood_archives.extend(part.blood_archives);
        self.roots.extend(part.roots);
        self.companions.extend(part.companions);
    }

    /// Compose all independent rlibs once. No foreign object or search path
    /// reaches rustc, even when the executable's entry is written in Rust.
    fn compose(&self) -> Result<Composition> {
        if self.rust.is_empty() {
            return Ok(Composition::default());
        }
        let mut cmd = self.rustc(Driver::Compose);
        let root = self.dir.join("gen/runtime.rs");
        cmd.args(["--crate-type=staticlib", "--crate-name=fh1_runtime"])
            .arg(&root);
        let mut files = vec![root.clone()];
        let mut text = String::new();
        for (name, path) in &self.rust {
            writeln!(text, "pub extern crate {name};")?;
            cmd.arg("--extern").arg(format!("{name}={}", path.display()));
            files.push(path.clone());
        }
        // ExitCode conversion can carry a Rust personality even for a
        // scalar main. Keep it with std in the native runtime archive.
        if !cfg!(target_env = "musl")
            && let Some(entry) = &self.plan.product.entry
            && self.project.modules[entry].lang == "rust"
        {
            writeln!(text, r#"
#[unsafe(export_name="main")]
pub extern "C" fn fh1_main() -> i32 {{
    let status = fh1_module_{entry}::fh1_start();
    // Stable ExitCode exposes equality but no integer accessor.
    let code = (0..=u8::MAX).find(|&n| status == std::process::ExitCode::from(n));
    // This C entry bypasses lang_start. Run Rust's stdout cleanup.
    std::process::exit(i32::from(code.unwrap_or(1)))
}}"#)?;
        }
        write(&root, text)?;
        let dest = self.dir.join("obj/libfh1_runtime.a");
        self.cache.run("rust-runtime", Driver::Compose, cmd, &files, &dest)?;
        let flags = fs::read_to_string(dest.with_added_extension("libs"))?;
        Ok(Composition {
            #[cfg(unix)]
            index: (!self.companions.is_empty()).then(|| rust_lto::compose(&dest, &self.companions)).transpose()?,
            archive: Some(dest),
            libraries: flags.split_whitespace().map(str::to_owned).collect(),
        })
    }

    /// Also validate archives that have no final executable link to diagnose
    /// missing providers. The manifest cannot vouch for a restored object.
    fn verify(&self, project: &Project) -> Result<()> {
        use object::{Object, ObjectSymbol, read::archive::ArchiveFile};
        let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
        let mut required = BTreeSet::new();
        let mut providers = BTreeSet::new();
        for (n, i) in &self.plan.interfaces {
            required.insert(format!("{prefix}{}", i.sentinel));
            required.extend(i.adapters().map(|name| format!("{prefix}{name}")));
            required.extend(i.lowered.values().map(|l| format!("{prefix}{}", l.symbol)));
            let module = &project.modules[n];
            if module.header.is_none() {
                continue;
            }
            if matches!(module.lang.as_str(), "cpp" | "objcpp") {
                // Keep the shim's exact reference (including parameter types)
                // so a different overload cannot satisfy it. Also allow C linkage.
                let bytes = fs::read(self.dir.join(format!("obj/{n}.o")))?;
                let shim = object::File::parse(&*bytes)?;
                for sym in shim.symbols().filter(|s| s.is_undefined()) {
                    let symbol = sym.name()?;
                    let Some(raw) = symbol.strip_prefix(prefix) else {
                        continue;
                    };
                    if i.lowered.contains_key(cpp_function_name(raw).unwrap_or(raw)) {
                        required.insert(symbol.to_owned());
                    }
                }
            } else {
                for (name, l) in &i.lowered {
                    let opt = if module.lang == "c" && l.optional && !l.presence() {
                        "try_"
                    } else {
                        ""
                    };
                    required.insert(format!("{prefix}{opt}{name}"));
                }
            }
        }
        let mut record = |s: &str| -> Result<()> {
            if required.contains(s) && !providers.insert(s.to_owned()) {
                return Err(format!("duplicate Hub provider {s}").into());
            }
            Ok(())
        };
        for path in self.objects.iter().chain(self.rust.iter().map(|(_, p)| p)) {
            let bytes = fs::read(path)?;
            if path
                .extension()
                .is_some_and(|e| e == "rlib" || e == "a")
            {
                let archive = ArchiveFile::parse(&*bytes)?;
                for sym in archive.symbols()?.ok_or("missing archive symbol table")? {
                    if let Ok(name) = std::str::from_utf8(sym?.name()) {
                        record(name)?
                    }
                }
            } else {
                let file = object::File::parse(&*bytes)?;
                for sym in file
                    .symbols()
                    .filter(|s| s.is_definition() && s.is_global() && !s.is_weak())
                {
                    if let Ok(name) = sym.name() {
                        record(name)?
                    }
                }
            }
        }
        if let Some(missing) = required.difference(&providers).next() {
            return Err(format!("missing Hub definition {missing}").into());
        }
        for (archive, expected) in &self.blood_archives {
            blood::verify_archive(archive, expected)?;
        }
        Ok(())
    }
}

pub(super) fn archive(objects: &[PathBuf], dest: &Path) -> Result<()> {
    if cfg!(target_os = "macos") {
        // Archive timestamps must not change the Go external link identity.
        return checked(Command::new("libtool").args(["-static", "-D", "-o"]).arg(dest).args(objects));
    }
    // MRI ADDLIB flattens the single Rust runtime archive on GNU hosts.
    use std::io::Write;
    use std::process::Stdio;
    let dir = dest.parent().unwrap();
    let mut script = String::from("create output.a\n");
    for (j, path) in objects.iter().enumerate() {
        let file = format!("member{j}");
        // Relative MRI names avoid drive letters and quoting. Hard links
        // need no symlink privileges on Windows.
        if fs::hard_link(path, dir.join(&file)).is_err() {
            fs::copy(path, dir.join(&file))?;
        }
        let op = if path.extension().is_some_and(|e| e == "a") {
            "addlib"
        } else {
            "addmod"
        };
        writeln!(script, "{op} {file}")?;
    }
    let ar = env::var_os("AR").map(PathBuf::from).unwrap_or_else(|| {
        let ar = program("ar", None);
        if ar.is_file() { ar } else { program("llvm-ar", None) }
    });
    let mut ar = Command::new(ar)
        .arg("-M")
        .current_dir(dir)
        .stdin(Stdio::piped())
        .spawn()?;
    ar.stdin
        .take()
        .unwrap()
        .write_all(format!("{script}save\nend\n").as_bytes())?;
    if !ar.wait()?.success() {
        return Err("archive creation failed".into());
    }
    fs::rename(dir.join("output.a"), dest)?;
    Ok(())
}

fn hub_archive(policy: allocator::AllocatorPolicy, target: &Target, base: &Path) -> Result<allocator::PreparedArchive> {
    let mut rustc = compiler("rustc", "RUSTC");
    let cargo = compiler("cargo", "CARGO");
    let mut id = String::new();
    let mut sysroot = PathBuf::new();
    if env::var_os(allocator::ENV_ALLOC_ARCHIVE).is_none_or(|v| v.is_empty()) {
        let out = rustc.arg("-vV").output()?;
        if !out.status.success() {
            return Err("cannot identify Hub allocator rustc".into());
        }
        id = String::from_utf8(out.stdout)?;
        let out = Command::new(rustc.get_program())
            .args(["--print", "sysroot"])
            .output()?;
        if !out.status.success() {
            return Err("cannot locate Hub allocator Rust sysroot".into());
        }
        sysroot = String::from_utf8(out.stdout)?.trim().into();
    }
    let (a, _) = allocator::prepare_archive(
        allocator::ArchiveKind::Hub,
        (!target.minimum_os.is_empty()).then_some(target.minimum_os.as_str()),
        policy,
        &target.triple,
        &store::forge_home(),
        base,
        Path::new(rustc.get_program()),
        Path::new(cargo.get_program()),
        &sysroot,
        wrapper::HOST_TARGET,
        &id,
    )?;
    Ok(a)
}

pub fn execute(project: &Project, plan: &Plan, manifest: &Path, output: &Path, opt: &Options) -> Result<PathBuf> {
    // Hub links with a GNU driver. rustc defaults to its own host, which
    // can differ from Forge's target when RUSTC or rustup selects a toolchain.
    if cfg!(windows) && opt.allocator.is_forge() && plan.target.triple.ends_with("-windows-msvc") {
        return Err(
            "Windows Hub requires the GNU/MinGW toolchain for --allocator=forge or forge-hardened. \
                    Use Forge built for x86_64-pc-windows-gnu with MinGW GCC or select --allocator=system."
                .into(),
        );
    }
    if cfg!(windows) && plan.order.iter().any(|n| project.modules[n].lang == "rust") {
        let msvc = plan.target.triple.ends_with("-windows-msvc")
            || String::from_utf8_lossy(
                &compiler("rustc", "RUSTC")
                    .arg("-vV")
                    .output()
                    .map_err(|e| format!("rustc -vV: {e}"))?
                    .stdout,
            )
            .lines()
            .any(|line| line.starts_with("host: ") && line.ends_with("-windows-msvc"));
        if msvc {
            return Err(
                "Windows Hub currently requires the GNU/MinGW toolchain for Rust modules. \
                        Use Forge and rustc built for x86_64-pc-windows-gnu with MinGW GCC instead of MSVC."
                    .into(),
            );
        }
    }
    let base = manifest.parent().unwrap();
    let dir = output
        .join(&plan.target.triple)
        .join(if opt.release { "release" } else { "dev" })
        .join(plan.name);
    let marker = dir.join(".manifest");
    if dir.exists() && !fs::read(&marker).is_ok_and(|p| p == manifest.as_os_str().as_encoded_bytes()) {
        return Err(format!("output directory belongs to another project: {}", dir.display()).into());
    }
    fs::create_dir_all(&dir)?;
    write(&marker, manifest.as_os_str().as_encoded_bytes())?;
    for d in ["iface", "gen", "obj"] {
        fs::create_dir_all(dir.join(d))?
    }
    let profile = if opt.release { "release" } else { "dev" };
    let lto = if !opt.release || opt.no_lto || plan.product.kind == "staticlib" {
        "off"
    } else {
        project.profile.get(profile).map_or("auto", |p| p.lto.as_str())
    };
    if blood::is_standalone(project, plan) {
        let entry = plan.product.entry.as_ref().unwrap();
        if opt.allocator.is_forge() || lto == "required" || !opt.require_inline.is_empty() {
            return Err(
                "Blood owns the runtime and link. Hub allocators and required LTO are unavailable"
                    .into(),
            );
        }
        let package = base.join(project.modules[entry].root.as_ref().unwrap());
        let inputs = super::link::Inputs {
            objects: Vec::new(),
            native: BTreeMap::new(),
            roots: Vec::new(),
        };
        let mut link = LinkPlan::new(project, plan, &dir, inputs, Composition::default(), None)?;
        link.blood_package = Some(package);
        return link.publish(plan, &dir, "off", opt, None, None);
    }
    let has_blood = plan.order.iter().any(|n| project.modules[n].lang == "blood");
    if has_blood && lto == "required" {
        return Err("required Hub LTO is unavailable across Blood staticlib modules".into());
    }
    let go = go::Group::prepare(project, plan, base, &dir, opt)?;
    if go.is_some() && (lto == "required" || !opt.require_inline.is_empty()) {
        return Err("required Hub LTO is unavailable across the cgo boundary".into());
    }
    let lto = if go.is_some() { "off" } else { lto };
    let private_store = if opt.no_store && (lto != "off" || go.is_some() || has_blood) {
        Some(PrivateDir::new_in(&dir, "store")?)
    } else {
        None
    };
    let mut b = Build {
        project,
        lto,
        require_rust_ir: lto == "required" || !opt.require_inline.is_empty(),
        private_store: private_store.as_ref(),
        dir,
        base,
        release: opt.release,
        plan,
        cache: &Cache::new(opt, plan, base),
        objects: vec![],
        native: BTreeMap::new(),
        rust: vec![],
        blood_archives: vec![],
        roots: vec![],
        companions: vec![],
    };
    let deps = jobs::dependencies(project, plan, go.is_some());
    let mut parts = jobs::run(&deps, opt.jobs, |i, active| {
        // Only immutable inputs and the synchronized cache are shared.
        // Each job owns its module's gen/, object names and link inputs.
        let mut part = b.clone();
        if let Some(n) = plan.order.get(i) {
            part.module(n, &project.modules[n], active)?;
        } else {
            part.go_group(go.as_ref().unwrap(), opt, active)?;
        }
        Ok(part)
    })?;
    let relays = go.as_ref().and_then(|_| parts.pop());
    for part in parts {
        b.append(part);
    }
    if plan.interfaces.values().any(Interface::uses_ownership) {
        let dir = b.dir.join("gen");
        let objc = plan
            .order
            .iter()
            .any(|n| matches!(project.modules[n].lang.as_str(), "objc" | "objcpp"));
        let path = dir.join(if objc { "ownership.m" } else { "ownership.c" });
        let mut runtime = ownership_runtime(opt.allocator.is_forge(), opt.allocator.is_hardened(), objc);
        if go.is_some() {
            runtime.push_str(go_handles());
        }
        if let Some(id) = opt.allocator.expected_layout_id() {
            let symbol = allocator::layout_sentinel_symbol(id);
            writeln!(
                runtime,
                "extern const unsigned char {symbol};\n__attribute__((used)) static const void *const fh1_layout=&{symbol};"
            )?;
        }
        write(&path, runtime)?;
        b.c(&format!("{}.ownership.contract", plan.order[0]), &path, &dir, &[], &[])?;
    }
    if let Some(relays) = relays {
        b.append(relays);
    }
    let private = b.private_store.map(PrivateDir::path);
    b.verify(project)?;
    if go.as_ref().is_some_and(|g| !g.external) {
        b.objects.push(b.dir.join("obj/group.a"));
    }
    let archive = if opt.allocator.is_forge() {
        Some(hub_archive(opt.allocator, &plan.target, base)?)
    } else {
        None
    };
    if opt.check && !go.as_ref().is_some_and(|g| g.external) {
        return Ok(b.dir);
    }
    let rust = b.compose()?;
    let inputs = super::link::Inputs { objects: b.objects, native: b.native, roots: b.roots };
    let mut link = LinkPlan::new(project, plan, &b.dir, inputs, rust, archive)?;
    link.publish(
        plan,
        &b.dir,
        lto,
        opt,
        private,
        go.as_ref().filter(|g| g.external),
    )
}
