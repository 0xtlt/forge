use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub hub: Hub,
    #[serde(default)]
    pub profile: BTreeMap<String, Profile>,
    pub modules: BTreeMap<String, Module>,
    pub targets: BTreeMap<String, Product>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hub {
    pub schema: u32,
    pub package: String,
    pub major: u32,
    pub default: String,
    pub target: Option<String>,
    pub minimum_os: Option<String>,
    pub cpu: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub lto: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Module {
    pub lang: String,
    pub go_mod: Option<PathBuf>,
    pub package: Option<String>,
    pub root: Option<PathBuf>,
    pub rt_prefix: Option<String>,
    pub namespace: Option<String>,
    pub zig_allocator: Option<bool>,
    pub header: Option<PathBuf>,
    pub standard: Option<String>,
    pub arc: Option<bool>,
    pub frameworks: Option<Vec<String>>,
    pub sources: Option<Vec<PathBuf>>,
    pub iface: Option<PathBuf>,
    pub exports: Option<Vec<String>>,
    #[serde(default)]
    pub deps: Vec<String>,
}
impl Module {
    pub fn sources(&self) -> &[PathBuf] {
        self.sources.as_deref().unwrap_or_default()
    }

    pub fn frameworks(&self) -> &[String] {
        self.frameworks.as_deref().unwrap_or_default()
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Product {
    pub kind: String,
    pub entry: Option<String>,
    #[serde(default)]
    pub public: Vec<String>,
}
pub struct Plan<'a> {
    pub name: &'a str,
    pub product: &'a Product,
    pub lto: &'a str,
    pub client: Option<script::Client<'a>>,
    pub blood: BTreeMap<String, blood::Packages>,
    pub order: Vec<String>,
    pub interfaces: BTreeMap<String, Interface>,
    pub target: Target,
}
impl Project {
    fn visit(
        &self,
        n: &str,
        path: &mut Vec<String>,
        seen: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) -> Result<()> {
        if seen.contains(n) {
            return Ok(());
        }
        if path.iter().any(|p| p == n) {
            path.push(n.into());
            return Err(format!(
                "cycle in deps: {}. Extract shared definitions into a leaf module",
                path.join(" -> ")
            )
            .into());
        }
        let m = self
            .modules
            .get(n)
            .ok_or_else(|| format!("unknown module {n} in dependency path {path:?}"))?;
        if !module_name(n) || path.len() > 512 {
            return Err(format!("invalid or excessively deep module path at {n}").into());
        }
        path.push(n.into());
        let deps: BTreeSet<_> = m.deps.iter().collect();
        if deps.len() != m.deps.len() {
            return Err(format!("duplicate dependency in {n}").into());
        }
        for dep in deps {
            self.visit(dep, path, seen, order)?
        }
        path.pop();
        seen.insert(n.into());
        order.push(n.into());
        Ok(())
    }
    pub fn plan<'a>(&'a self, base: &Path, name: &'a str, opt: &Options) -> Result<Plan<'a>> {
        let h = &self.hub;
        if h.schema != 1 || !module_name(&h.package) || !module_name(name) {
            return Err("expected schema = 1 and lowercase package and target names".into());
        }
        for (k, v) in &self.profile {
            if !matches!(k.as_str(), "dev" | "release")
                || !(v.lto == "off" || k == "release" && matches!(v.lto.as_str(), "auto" | "required"))
            {
                return Err(format!("unsupported profile {k}: use dev or release with lto = 'off' (release also accepts 'auto' or 'required')").into());
            }
        }
        let mut target = host();
        if h.target.as_ref().is_some_and(|t| t != &target.triple) || h.cpu.as_deref().is_some_and(|c| c != "baseline") {
            return Err(format!("Hub requires host target {} and cpu = 'baseline'", target.triple).into());
        }
        if let Some(os) = &h.minimum_os {
            if !cfg!(target_os = "macos") || !os.split('.').all(|v| v.parse::<u16>().is_ok()) {
                return Err("expected a macOS minimum_os version".into());
            }
            target.minimum_os = os.clone();
        }
        let product = self.targets.get(name).ok_or_else(|| format!("unknown target {name}"))?;
        let lto = if !opt.release || opt.no_lto || product.kind == "staticlib" {
            "off"
        } else {
            self.profile.get("release").map_or("auto", |p| p.lto.as_str())
        };
        let roots = match (product.kind.as_str(), &product.entry, product.public.is_empty()) {
            ("bin", Some(n), true) => std::slice::from_ref(n),
            ("staticlib" | "cdylib" | "sharedlib" | "c-shared", None, false) => &product.public,
            _ => {
                return Err(format!("{name}: expected bin with entry or staticlib/cdylib/c-shared with public modules").into());
            }
        };
        if roots.iter().collect::<BTreeSet<_>>().len() != roots.len() {
            return Err(format!("duplicate public module in {name}").into());
        }
        let mut order = vec![];
        let mut seen = BTreeSet::new();
        for n in roots {
            self.visit(n, &mut vec![], &mut seen, &mut order)?
        }
        let mut interfaces = BTreeMap::new();
        let mut client = None;
        for n in &order {
            let m = &self.modules[n];
            if matches!(m.lang.as_str(), "js" | "ts" | "php") {
                if product.entry.as_ref() != Some(n) {
                    return Err(format!("{n}: JS/TS/PHP modules are clients only in Phase 1, use a bin entry").into());
                }
                client = Some(script::Client::resolve(base, n, m, &interfaces)?);
                continue;
            }
            if m.deps
                .iter()
                .any(|d| matches!(d.as_str(), "implementation" | "exports" | "lib" | "root"))
            {
                return Err(format!("modules.{n}.deps collides with a generated binding name").into());
            }
            if m.zig_allocator == Some(true) && (m.lang != "zig" || m.deps.iter().any(|d| d == "forge_alloc")) {
                return Err(format!("{n}: zig_allocator needs a Zig module without a forge_alloc dependency").into());
            }
            if m.lang != "go" && (m.go_mod.is_some() || m.package.is_some()) {
                return Err(format!("{n}: go_mod and package require lang = 'go'").into());
            }
            if m.lang != "blood" && (m.rt_prefix.is_some() || m.namespace.is_some()) {
                return Err(format!("{n}: rt_prefix and namespace require lang = 'blood'").into());
            }
            let objc = matches!(m.lang.as_str(), "objc" | "objcpp");
            let cpp = matches!(m.lang.as_str(), "cpp" | "objcpp");
            if (objc || m.lang == "swift" || !m.frameworks().is_empty()) && !cfg!(target_os = "macos") {
                return Err(format!("{n}: Swift, Objective-C and frameworks require macOS").into());
            }
            if m.arc.is_some() && (!objc || m.arc == Some(false))
                || m.standard
                    .as_ref()
                    .is_some_and(|s| !cpp || !matches!(s.as_str(), "c++23" | "gnu++23"))
                || m.frameworks().iter().any(|f| !identifier(f))
            {
                return Err(format!("{n}: invalid framework, ARC or C++23 settings").into());
            }
            let extensions: &[&str] = match m.lang.as_str() {
                "cpp" => &["cpp", "cc", "cxx"],
                "objc" => &["m"],
                "objcpp" => &["mm"],
                "swift" => &["swift"],
                _ => &[],
            };
            if !extensions.is_empty()
                && m.sources()
                    .iter()
                    .any(|p| !extensions.contains(&p.extension().and_then(|e| e.to_str()).unwrap_or_default()))
            {
                return Err(format!("{n}: expected sources with extensions {extensions:?}").into());
            }
            match m.lang.as_str() {
                "blood" => {
                    let has_pkg = m
                        .root
                        .as_ref()
                        .is_some_and(|p| p.ends_with("package.blood"));
                    if !has_pkg || !m.sources().is_empty() || m.header.is_some() || !m.frameworks().is_empty() {
                        return Err(format!(
                            "{n}: Blood requires root = 'path/package.blood' and no sources, header or frameworks"
                        )
                        .into());
                    }
                    let is_entry = product.entry.as_ref() == Some(n);
                    if is_entry && (m.iface.is_some() || m.exports.is_some()) {
                        return Err(format!(
                            "{n}: put Blood exports in a library module separate from a standalone bin entry"
                        )
                        .into());
                    }
                    let standalone = product.kind == "bin"
                        && is_entry
                        && m.deps.is_empty()
                        && m.exports.is_none()
                        && m.iface.is_none()
                        && m.rt_prefix.is_none()
                        && m.namespace.is_none();
                    if standalone {
                        if opt.allocator.is_forge()
                            || lto == "required"
                            || !opt.require_inline.is_empty()
                        {
                            return Err("Blood owns the runtime and link. Hub allocators and required LTO are unavailable".into());
                        }
                        if h.minimum_os.is_some() {
                            return Err(format!(
                                "{n}: standalone Blood bin does not support minimum_os"
                            )
                            .into());
                        }
                    } else {
                        if product.kind == "bin"
                            && is_entry
                            && m.deps.is_empty()
                            && m.exports.is_none()
                            && m.iface.is_none()
                        {
                            return Err(format!(
                                "{n}: standalone Blood bin does not support rt_prefix or namespace"
                            )
                            .into());
                        }
                        if !blood::supported_staticlib_host() {
                            return Err(format!(
                                "{n}: mixed Blood Hub modules require macOS arm64 or Linux x86_64/arm64"
                            )
                            .into());
                        }
                        if lto == "required" {
                            return Err(
                                "required Hub LTO is unavailable across Blood staticlib modules"
                                    .into(),
                            );
                        }
                        if let Some(prefix) = &m.rt_prefix
                            && !blood::valid_rt_prefix(prefix)
                        {
                            return Err(format!(
                                "{n}: invalid Blood rt_prefix {prefix:?}: expected [A-Za-z][A-Za-z0-9_]* (<= 32 chars, no trailing '_', not 'blood')"
                            )
                            .into());
                        }
                        if let Some(ns) = &m.namespace
                            && !blood::valid_namespace(ns)
                        {
                            return Err(format!("{n}: invalid Blood namespace {ns:?}").into());
                        }
                        if let Some(os) = &h.minimum_os
                            && os
                                .split('.')
                                .next()
                                .and_then(|v| v.parse::<u16>().ok())
                                .is_none_or(|major| major < 15)
                        {
                            return Err(format!(
                                "{n}: Blood requires macOS 15.0 or newer (minimum_os >= 15.0)"
                            )
                            .into());
                        }
                    }
                }
                "go" => {
                    let valid_package = m.package.as_deref().is_some_and(|p| {
                        p == "."
                            || p.strip_prefix("./").is_some_and(|tail| {
                                tail.split('/')
                                    .all(|c| !matches!(c, "" | "." | "..") && !c.contains(['\\', '"', '\n', '\r']))
                            })
                    });
                    if !valid_package
                        || !m.go_mod.as_ref().is_some_and(|p| p.ends_with("go.mod"))
                        || !m.sources().is_empty()
                        || m.header.is_some()
                        || m.root.is_some()
                    {
                        return Err(
                            format!("{n}: Go requires go_mod = 'path/go.mod' and package = '.' or './subdir'").into(),
                        );
                    }
                    if product.entry.as_ref() == Some(n) && (m.iface.is_some() || m.exports.is_some()) {
                        return Err(format!(
                            "{n}: put Go exports in an importable package separate from the main entry"
                        )
                        .into());
                    }
                }
                "swift" if m.root.is_none() && !m.sources().is_empty() && m.header.is_none() => {}
                "c" | "cpp" | "objc" | "objcpp"
                    if m.root.is_none()
                        && !m.sources().is_empty()
                        && (m.sources().len() == 1 || m.header.is_some()) => {}
                "zig" | "rust" if m.root.is_some() && m.sources().is_empty() && m.header.is_none() => {}
                "c" | "zig" | "rust" | "swift" | "cpp" | "objc" | "objcpp" => {
                    return Err(format!(
                        "{n}: use root for standalone Rust/Zig, sources for Swift/Clang and header for multiple Clang sources"
                    )
                    .into());
                }
                other => {
                    return Err(format!(
                        "{n}: unsupported language {other}, use blood, c, cpp, objc, objcpp, swift, rust, go, zig, js, ts or php"
                    )
                    .into());
                }
            }
            for p in m.sources().iter().chain(&m.root).chain(&m.header).chain(&m.go_mod) {
                if !base.join(p).is_file() {
                    return Err(format!("{n}: missing source {}", p.display()).into());
                }
            }
            let mut c = match (&m.iface, &m.exports) {
                (Some(p), None) => {
                    parse(&fs::read_to_string(base.join(p))?).map_err(|e| format!("{}: {e}", p.display()))?
                }
                (None, Some(lines)) => inline(lines).map_err(|e| format!("modules.{n}.exports: {e}"))?,
                (None, None) if product.entry.as_ref() == Some(n) => continue,
                _ => return Err(format!("{n}: specify exactly one of iface or exports").into()),
            };
            let deps = m.deps.iter().map(|d| (d.clone(), &interfaces[d])).collect();
            c.imports(&deps)?;
            let iface = Interface::resolve(&h.package, h.major, n, target.clone(), c)?;
            interfaces.insert(n.clone(), iface);
        }
        let go = order.iter().any(|n| self.modules[n].lang == "go");
        if go && matches!(product.kind.as_str(), "cdylib" | "sharedlib") || !go && product.kind == "c-shared" {
            return Err(
                "select c-shared explicitly for one Go runtime per process, or cdylib for a native library".into(),
            );
        }
        validate_c_symbols(interfaces.values())?;
        // Validate Blood-facing contracts and unique Blood runtime prefixes.
        let mut blood_prefixes = BTreeSet::new();
        let mut blood = BTreeMap::new();
        for n in &order {
            let m = &self.modules[n];
            if m.lang != "blood" {
                continue;
            }
            let mut checked = BTreeSet::new();
            let mut worklist: Vec<&str> = m.deps.iter().map(String::as_str).collect();
            if let Some(i) = interfaces.get(n) {
                i.blood_validate()?;
                worklist.extend(i.blood_type_imports());
            }
            while let Some(dep) = worklist.pop() {
                if !checked.insert(dep) {
                    continue;
                }
                let iface = &interfaces[dep];
                iface.blood_validate()?;
                worklist.extend(iface.blood_type_imports());
            }
            let standalone = product.kind == "bin"
                && product.entry.as_ref() == Some(n)
                && m.deps.is_empty()
                && m.exports.is_none()
                && m.iface.is_none()
                && m.rt_prefix.is_none()
                && m.namespace.is_none();
            if !standalone {
                let prefix = blood::rt_prefix(self, n);
                if !blood_prefixes.insert(prefix.clone()) {
                    return Err(format!(
                        "{n}: duplicate Blood rt_prefix {prefix:?}; assign distinct rt_prefix values"
                    )
                    .into());
                }
                let package = base.join(m.root.as_ref().unwrap());
                blood.insert(n.clone(), blood::Packages::read(&package)?);
            }
        }
        // Swift and Objective-C flatten the module and binding names.
        // Check the resulting spelling per compilation, including headers.
        for n in &order {
            let m = &self.modules[n];
            if !matches!(m.lang.as_str(), "swift" | "objc" | "objcpp") {
                continue;
            }
            let mut used = BTreeSet::new();
            for dep in m.deps.iter().chain(std::iter::once(n)) {
                let Some(i) = interfaces.get(dep) else {
                    continue;
                };
                let namespace = title(dep);
                if !used.insert(namespace.clone()) {
                    return Err(format!("{n}: colliding facade {namespace}").into());
                }
                if m.lang == "swift" {
                    for helper in i.swift_ownership_names() {
                        let spelling = format!("{namespace}{helper}");
                        if !used.insert(spelling.clone()) {
                            return Err(format!("{n}: colliding facade {spelling}").into());
                        }
                    }
                }
                for binding in i.contract.functions.keys().chain(i.contract.types.keys()) {
                    let spelling = format!("{namespace}{}", title(&binding.replace('.', "_")));
                    if !used.insert(spelling.clone()) {
                        return Err(format!("{n}: colliding facade {spelling}").into());
                    }
                }
            }
        }
        Ok(Plan {
            name,
            product,
            client,
            lto,
            blood,
            order,
            interfaces,
            target,
        })
    }
}
