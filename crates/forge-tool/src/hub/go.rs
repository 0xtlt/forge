//! All Go packages in an image share one go.work and one final cmd/go
//! invocation. No native implementation input is placed in a cgo package.
use super::build::{archive, checked};
use super::cache::write;
use super::*;
use crate::{forge_go, private_tmp::PrivateDir};
use std::fmt::Write as _;

pub(super) struct Group {
    dir: PathBuf,
    package: String,
    env: BTreeMap<String, String>,
    mode: String,
    pub external: bool,
    shared: bool,
}

fn query(cmd: &mut Command) -> Result<String> {
    let output = cmd
        .output()
        .map_err(|e| format!("Hub requires a working Go toolchain with cgo: {e}"))?;
    // A failed posix_spawn can also surface as a child exit with no diagnostic.
    if output.status.code() == Some(127) && output.stderr.is_empty() {
        return Err("Hub requires a working Go toolchain with cgo: go exited with status 127".into());
    }
    if !output.status.success() {
        return Err(format!("incompatible Go workspace: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(String::from_utf8(output.stdout)?)
}

fn toolchain(target: &Target) -> Result<(BTreeMap<String, String>, String)> {
    let os = if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(all(target_os = "linux", target_env = "gnu")) {
        "linux"
    } else {
        return Err("Hub cgo requires macOS or GNU/Linux on arm64 or amd64".into());
    };
    let arch = match env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "amd64",
        _ => return Err("Hub cgo requires arm64 or amd64".into()),
    };
    let mut vars = BTreeMap::from([
        ("GOTOOLCHAIN".into(), "local".into()),
        ("CGO_ENABLED".into(), "1".into()),
    ]);
    let raw = query(Command::new("go").envs(&vars).env("GOWORK", "off").args([
        "env",
        "-json",
        "GOOS",
        "GOARCH",
        "GOVERSION",
        "GOFLAGS",
        "CGO_LDFLAGS",
    ]))?;
    let info: BTreeMap<String, String> = serde_json::from_str(&raw)?;
    if info["GOOS"] != os || info["GOARCH"] != arch {
        return Err(format!(
            "unsupported cgo cross-target {}/{}: expected GOOS={os} GOARCH={arch}",
            info["GOOS"], info["GOARCH"]
        )
        .into());
    }
    let version = info["GOVERSION"]
        .strip_prefix("go")
        .ok_or("Hub requires a Go release")?;
    if !version.starts_with("1.")
        || version
            .split('.')
            .nth(1)
            .and_then(|v| v.parse::<u32>().ok())
            .is_none_or(|v| v < 24)
    {
        return Err("Hub requires Go 1.24 or newer with cgo".into());
    }
    for flag in forge_go::quoted_split(&info["GOFLAGS"]).ok_or("invalid GOFLAGS")? {
        if matches!(
            flag.trim_start_matches('-').split('=').next().unwrap(),
            "buildmode" | "ldflags" | "overlay" | "toolexec" | "linkshared" | "modfile" | "compiler"
        ) {
            return Err(format!("GOFLAGS {flag} conflicts with the single Go runtime and external link").into());
        }
    }
    if forge_go::quoted_split(&info["CGO_LDFLAGS"])
        .is_none_or(|flags| flags.iter().any(|f| !f.starts_with("-O") && !f.starts_with("-g")))
    {
        return Err("CGO_LDFLAGS cannot supply extra libraries or a second Go runtime to Hub".into());
    }
    vars.insert("GOOS".into(), os.into());
    vars.insert("GOARCH".into(), arch.into());
    if !target.minimum_os.is_empty() {
        vars.insert("MACOSX_DEPLOYMENT_TARGET".into(), target.minimum_os.clone());
    }
    Ok((vars, version.to_owned()))
}

impl Group {
    pub fn prepare(project: &Project, plan: &Plan, base: &Path, output: &Path, opt: &Options) -> Result<Option<Self>> {
        let modules = plan
            .order
            .iter()
            .filter(|n| project.modules[*n].lang == "go")
            .collect::<Vec<_>>();
        if modules.is_empty() {
            return Ok(None);
        }
        let (mut env, version) = toolchain(&plan.target)?;
        let mode = opt
            .go_mode
            .clone()
            .or_else(|| env::var(forge_go::MODE_ENV).ok().or_else(|| env::var(forge_go::MODE_ALIAS).ok()).filter(|v| !v.trim().is_empty()))
            .unwrap_or_else(|| "forge".into());
        if !matches!(mode.as_str(), "cache" | "forge") {
            return Err("Hub --go-mode must be cache or forge".into());
        }
        let dir = output.join("gen/go-work");
        fs::create_dir_all(&dir)?;
        let mut roots = BTreeMap::new();
        let mut imports = BTreeSet::new();
        let mut package_dirs = BTreeSet::new();
        let mut packages = BTreeSet::new();
        let mut main = None;
        let mut shims = BTreeMap::new();
        let mut bindings = BTreeMap::new();
        for n in modules {
            let m = &project.modules[n];
            let gomod = base.join(m.go_mod.as_ref().unwrap()).canonicalize()?;
            let root = gomod.parent().unwrap();
            let raw = query(
                Command::new("go")
                    .envs(&env)
                    .env("GOWORK", "off")
                    .current_dir(root)
                    .args(["mod", "edit", "-json"]),
            )?;
            let spec: serde_json::Value = serde_json::from_str(&raw)?;
            let module = spec["Module"]["Path"].as_str().ok_or("missing Go module path")?;
            if module == "forge.local/hub"
                || module.starts_with("forge.local/hub/")
                || roots
                    .insert(module.to_string(), root.to_owned())
                    .is_some_and(|p| p != root)
            {
                return Err(format!("incompatible Go workspace: duplicate or reserved module {module}").into());
            }
            let sub = m.package.as_deref().unwrap();
            let path = root
                .join(sub)
                .canonicalize()
                .map_err(|e| format!("{n}: missing Go package {sub}: {e}"))?;
            let pkg = format!("{module}{}", &sub[1..]);
            if !path.starts_with(root) || !packages.insert(pkg.clone()) {
                return Err(format!("incompatible Go package {pkg}: select each package once").into());
            }
            package_dirs.insert(path.clone());
            if plan.product.entry.as_ref() == Some(n) {
                main = Some((pkg, path));
            } else {
                let i = &plan.interfaces[n];
                bindings.insert(n, Side::Export);
                shims.insert(format!("zz_fh1_{n}.gen.go"), i.go_exports(&pkg));
            }
            for d in &m.deps {
                if project.modules[d].lang != "go" {
                    bindings.insert(d, Side::Import);
                    imports.insert(d.as_str());
                }
            }
        }
        let shared = plan.product.kind == "c-shared";
        let external = main.is_some() || shared;
        let mut work = format!("go {version}\nuse (\n.\n");
        for root in roots.values() {
            writeln!(work, "{:?}", root.to_str().ok_or("non-UTF8 Go module path")?)?
        }
        work.push_str(")\n");
        write(&dir.join("go.mod"), format!("module forge.local/hub\n\ngo {version}\n"))?;
        write(&dir.join("go.work"), work)?;
        env.insert("GOWORK".into(), dir.join("go.work").to_str().unwrap().into());

        let mut files = BTreeSet::new();
        // A client may see a producer's types only through a middle
        // contract. Generate their defining packages in dependency order.
        for n in plan.order.iter().rev() {
            if bindings.contains_key(n) {
                for module in plan.interfaces[n].go_type_imports() {
                    let (dep, _) = project.modules.get_key_value(module).unwrap();
                    bindings.entry(dep).or_insert(Side::Import);
                }
            }
        }
        let internal = dir.join("internal/fh1");
        if bindings.keys().any(|n| plan.interfaces[*n].uses_ownership()) {
            fs::create_dir_all(&internal)?;
            let (header, api) = go_ownership();
            write(&internal.join("hub.h"), header)?;
            write(&internal.join("hub.go"), api)?;
            files.extend([internal.join("hub.h"), internal.join("hub.go")]);
        }
        for (n, side) in bindings {
            if matches!(
                n.as_str(),
                "go" | "map"
                    | "chan"
                    | "func"
                    | "select"
                    | "range"
                    | "interface"
                    | "fallthrough"
                    | "package"
                    | "import"
            ) {
                return Err(format!("Go keyword cannot name a binding package: {n}").into());
            }
            let i = &plan.interfaces[n];
            let folder = dir.join(n);
            fs::create_dir_all(&folder)?;
            let header = folder.join("hub.h");
            let api = folder.join("hub.go");
            write(&header, i.go_header(side))?;
            write(&api, i.generate(Language::Go, side))?;
            files.extend([header, api]);
            if side == Side::Import {
                let file = folder.join("guard.c");
                write(&file, guard(Language::Go, &format!("fh1_go_guard_{n}"), &[i]))?;
                files.insert(file);
            }
        }
        // A blank import keeps each client guard even if the body contains no calls.
        let start = go_main(main.is_some(), &imports.into_iter().collect::<Vec<_>>());
        shims.insert("zz_fh1.gen.go".into(), start);
        let mut overlay = BTreeMap::new();
        // cmd/go discovers native sources by directory. A provider next to
        // main.go must still be compiled only by its native Hub action.
        for n in &plan.order {
            let m = &project.modules[n];
            for file in m.sources().iter().chain(&m.header) {
                let path = base.join(file).canonicalize()?;
                if package_dirs.contains(path.parent().unwrap()) {
                    overlay.insert(path, PathBuf::new());
                }
            }
        }
        let (package, entry) = main.unwrap_or_else(|| ("forge.local/hub/fh1_main".into(), dir.join("fh1_main")));
        let staging = dir.join("fh1_main");
        fs::create_dir_all(&staging)?;
        for (name, src) in shims {
            let file = staging.join(&name);
            if entry != staging {
                let dest = entry.join(name);
                if dest.exists() {
                    return Err(format!("Go overlay would replace {}", dest.display()).into());
                }
                overlay.insert(dest, file.clone());
            }
            write(&file, src)?;
            files.insert(file);
        }
        // A removed contract must disappear from the workspace as well.
        let index = dir.join("generated.json");
        if index.is_file() {
            for path in serde_json::from_slice::<Vec<PathBuf>>(&fs::read(&index)?)? {
                if !files.contains(&path)
                    && (path.parent().and_then(Path::parent) == Some(&dir) || path.parent() == Some(&internal))
                    && path.is_file()
                {
                    fs::remove_file(path)?;
                }
            }
        }
        write(&index, serde_json::to_vec(&files)?)?;
        write(
            &dir.join("overlay.json"),
            serde_json::to_vec(&serde_json::json!({"Replace":overlay}))?,
        )?;
        let deps = query(Command::new("go").current_dir(&dir).envs(&env).args([
            "list",
            "-overlay=overlay.json",
            "-deps",
            "-f",
            "{{if and (not .Standard) (or .CgoLDFLAGS .CgoPkgConfig .SysoFiles)}}{{.ImportPath}}{{end}}",
            &package,
        ]))?;
        if !deps.trim().is_empty() {
            return Err(format!(
                "untracked native links in {} could introduce a second Go runtime; declare providers in the Hub graph",
                deps.trim()
            )
            .into());
        }
        Ok(Some(Self {
            dir,
            package,
            env,
            mode,
            external,
            shared,
        }))
    }

    pub fn build(
        &self,
        dest: &Path,
        opt: &Options,
        private: Option<&Path>,
        flags: Option<&str>,
        active: usize,
    ) -> Result<Vec<String>> {
        let mut cmd = Command::new(env::current_exe()?);
        cmd.current_dir(&self.dir)
            .envs(&self.env)
            .arg("go")
            .arg(format!("--forge-mode={}", self.mode));
        if opt.explain {
            cmd.arg("--forge-explain");
        }
        if let Some(store) = private {
            cmd.env("FORGE_STORE", store);
        }
        cmd.args([
            "build",
            "-overlay=overlay.json",
            "-trimpath",
            "-buildvcs=false",
            "-pgo=off",
        ]);
        if !self.external {
            // The archive runs alongside native module workers.
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            let packages = (cores / active).max(1);
            cmd.arg("-buildmode=c-archive").arg(format!("-p={packages}"));
        }
        if self.shared {
            cmd.arg("-buildmode=c-shared");
        }
        if let Some(flags) = flags {
            cmd.arg(format!("-ldflags={flags}"));
        }
        checked(cmd.arg("-o").arg(dest).arg(&self.package))?;
        Ok(cmd.get_args().map(|arg| arg.to_string_lossy().into_owned()).collect())
    }
}

/// A path is itself part of cmd/go's link action. Never overwrite an
/// existing archive with different bytes, even after a local cache edit.
pub(super) fn immutable(dir: &Path, objects: &[PathBuf]) -> Result<PathBuf> {
    let tmp = PrivateDir::new_in(dir, "archive")?;
    let path = tmp.path().join("native.a");
    if objects.len() == 1 && objects[0].extension().is_some_and(|e| e == "a") {
        fs::copy(&objects[0], &path)?;
    } else {
        archive(objects, &path)?;
    }
    let digest = blake3::hash(&fs::read(&path)?);
    let dest = dir.join(format!("lib{}.a", digest.to_hex()));
    if dest.exists() {
        if blake3::hash(&fs::read(&dest)?) != digest {
            return Err(format!("corrupt immutable archive {}", dest.display()).into());
        }
    } else {
        fs::rename(path, &dest)?;
    }
    Ok(dest)
}

// The Hub build lock covers this target through the external link. Retain
// all groups in this plan, including content-addressed copies of Rust libs.
pub(super) fn prune_archives(dir: &Path, current: &BTreeSet<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix("lib")?.strip_suffix(".a"))
            .is_some_and(|hash| blake3::Hash::from_hex(hash).is_ok())
            && !current.contains(&path)
        {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

pub(super) fn ldflags(args: &[String]) -> Result<String> {
    let ext = forge_go::quoted_join(&args.iter().map(String::as_str).collect::<Vec<_>>())
        .ok_or("unrepresentable cgo linker argument")?;
    forge_go::quoted_join(&["-linkmode=external", &format!("-extldflags={ext}")])
        .ok_or_else(|| "unrepresentable cgo linker flags".into())
}
