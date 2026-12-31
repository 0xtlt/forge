//! Single-file clients. Build and plan do not need an installed runtime.
use super::*;
use std::ffi::OsString;

pub(super) struct Client<'a> {
    pub module: &'a Module,
    root: PathBuf,
}

impl<'a> Client<'a> {
    pub fn resolve(base: &Path, name: &str, m: &'a Module, interfaces: &BTreeMap<String, Interface>) -> Result<Self> {
        if !cfg!(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))) {
            return Err("Hub JS/TS/PHP clients require macOS or GNU/Linux".into());
        }
        let unsupported = [
            ("exports", m.exports.is_some()),
            ("iface", m.iface.is_some()),
            ("sources", m.sources.is_some()),
            ("header", m.header.is_some()),
            ("frameworks", m.frameworks.is_some()),
            ("go_mod", m.go_mod.is_some()),
            ("package", m.package.is_some()),
            ("rt_prefix", m.rt_prefix.is_some()),
            ("namespace", m.namespace.is_some()),
            ("zig_allocator", m.zig_allocator.is_some()),
            ("standard", m.standard.is_some()),
            ("arc", m.arc.is_some()),
        ];
        if let Some((field, _)) = unsupported.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{name}: {field} is unsupported for JS/TS/PHP clients in Phase 1, use only root and deps on a bin entry"
            )
            .into());
        }
        let extensions: &[&str] = match m.lang.as_str() {
            "js" => &["mjs", "js", "cjs"],
            "ts" => &["ts", "mts"],
            "php" => &["php"],
            _ => unreachable!(),
        };
        let Some(root) = m.root.as_ref().filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| extensions.contains(&e))
        }) else {
            return Err(format!("{name}: {} requires root with extension {extensions:?}", m.lang).into());
        };
        let root = base.join(root);
        if !root.is_file() {
            return Err(format!("{name}: missing source {}", root.display()).into());
        }
        let imports = m.deps.iter().map(|dep| &interfaces[dep]).collect::<Vec<_>>();
        if m.lang == "php" {
            if usize::BITS != 64 {
                return Err("Hub PHP clients require a 64-bit platform".into());
            }
            validate_php_bindings(&imports)?;
        } else {
            validate_js_bindings(&imports)?;
        }
        Ok(Self { module: m, root })
    }

    pub fn php(&self) -> bool {
        self.module.lang == "php"
    }

    pub fn library(&self, name: &str) -> String {
        if self.php() {
            format!("lib{name}{}", env::consts::DLL_SUFFIX)
        } else {
            format!("{name}.node")
        }
    }

    /// The entry, bindings and native image form one relocatable directory.
    /// No source-tree files or package manager state are modified.
    pub fn stage(&self, plan: &Plan, bin: &Path, check: bool) -> Result<(PathBuf, String)> {
        let imports: Vec<_> = self.module.deps.iter().map(|d| &plan.interfaces[d]).collect();
        let image = self.library(plan.name);
        let files = if self.php() {
            php_bindings(&imports, &image)?
        } else {
            js_bindings(&imports, &image)?
        };
        let mut key = Hasher::derive_key("forge hub script v1");
        let entry = Path::new(plan.name).with_extension(self.root.extension().unwrap());
        let source = fs::read(&self.root)?;
        key.field(entry.as_os_str().as_encoded_bytes());
        key.field(&source);
        let staged = bin.join(&entry);
        fs::write(&staged, source)?;
        if !self.php() {
            let package = "{\"type\":\"module\"}\n";
            key.field(package);
            fs::write(bin.join("package.json"), package)?;
        }
        let runtime = if check { self.runtime()? } else { None };
        if let Some(runtime) = &runtime {
            runtime.check(&staged, &self.root)?;
        } else if check {
            eprintln!("hub: {} runtime unavailable, skipping syntax check", self.module.lang);
        }
        let dir = bin.join("forge");
        fs::create_dir(&dir)?;
        for (name, body) in files {
            key.field(&name);
            key.field(&body);
            let path = dir.join(&name);
            fs::write(&path, body)?;
            if let Some(runtime) = &runtime
                && path.extension().is_some_and(|e| e == "php" || e == "mjs")
            {
                runtime.check(&path, &Path::new("forge").join(name))?;
            }
        }
        Ok((entry, key.hex()))
    }

    pub fn command(&self, entry: &Path) -> Result<Command> {
        let runtime = self.runtime()?.ok_or(if self.php() {
            "PHP client requires PHP 8.1+ with FFI (set FORGE_PHP_BIN)"
        } else if self.module.lang == "ts" {
            "TypeScript requires Node.js 22.6+ or Bun (set FORGE_JS_BIN)"
        } else {
            "JS/TS client requires Node.js or Bun (set FORGE_JS_BIN)"
        })?;
        let mut cmd = runtime.command(entry);
        if self.php() {
            let autoload = entry.parent().unwrap().join("forge/autoload.php");
            // PHP parses -d as ini text. Keep quotes, semicolons and
            // variable references in paths out of that grammar.
            cmd.env("FORGE_PHP_AUTOLOAD", autoload).args([
                "-d",
                "ffi.enable=true",
                "-d",
                "auto_prepend_file=${FORGE_PHP_AUTOLOAD}",
            ]);
        }
        cmd.arg(entry);
        Ok(cmd)
    }

    fn runtime(&self) -> Result<Option<Runtime>> {
        let (keys, defaults): (&[_], &[_]) = if self.php() {
            (&["FORGE_PHP_BIN"], &["php"])
        } else {
            (&["FORGE_JS_BIN", "FORGE_NODE_BIN"], &["node", "bun"])
        };
        let requested = keys.iter().find_map(env::var_os);
        for default in defaults {
            let bin = requested.clone().unwrap_or_else(|| OsString::from(default));
            let out = match crate::child::output(Command::new(&bin).arg("--version")) {
                Ok(out) if out.status.success() => out,
                Ok(_) => return Err(format!("{bin:?} --version failed").into()),
                Err(e) if requested.is_none() && e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("cannot run {bin:?}: {e}").into()),
            };
            let version = String::from_utf8_lossy(&out.stdout);
            let version = version.trim();
            let kind = if self.php() {
                let php = version
                    .lines()
                    .find_map(|s| s.strip_prefix("PHP ").and_then(version_pair));
                if php.is_none_or(|v| v < (8, 1)) {
                    if requested.is_some() {
                        return Err(format!("expected PHP 8.1+ from {bin:?}").into());
                    }
                    continue;
                }
                RuntimeKind::Php
            } else if let Some(node) = version.strip_prefix('v') {
                match node_flags(node, self.module.lang == "ts") {
                    Ok(strip) => RuntimeKind::Node { strip },
                    Err(_) if requested.is_none() => continue,
                    Err(e) => return Err(e.into()),
                }
            } else {
                RuntimeKind::Bun
            };
            return Ok(Some(Runtime { bin, kind }));
        }
        Ok(None)
    }
}

fn version_pair(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

fn node_flags(version: &str, ts: bool) -> std::result::Result<bool, String> {
    let Some((major, minor)) = version_pair(version) else {
        return Err(format!("invalid Node.js version: {version}"));
    };
    if ts && (major, minor) < (22, 6) {
        return Err(format!(
            "TypeScript requires Node.js 22.6+ or Bun, found Node.js {version}"
        ));
    }
    Ok(ts && matches!((major, minor), (22, 6..18) | (23, 0..6)))
}

struct Runtime {
    bin: OsString,
    kind: RuntimeKind,
}
enum RuntimeKind {
    Node { strip: bool },
    Bun,
    Php,
}
impl Runtime {
    fn command(&self, file: &Path) -> Command {
        let mut cmd = Command::new(&self.bin);
        if matches!(self.kind, RuntimeKind::Node { strip: true }) && is_typescript(file) {
            cmd.arg("--experimental-strip-types");
        }
        cmd
    }

    fn check(&self, file: &Path, source: &Path) -> Result<()> {
        let mut cmd = self.command(file);
        match self.kind {
            RuntimeKind::Php => {
                cmd.arg("-l");
            }
            RuntimeKind::Node { .. } if is_typescript(file) => {
                cmd.args(["--input-type=module", "-e", include_str!("check_ts.mjs")]);
            }
            RuntimeKind::Node { .. } => {
                cmd.arg("--check");
            }
            RuntimeKind::Bun => {
                // Bun has no node --check. Parse without importing the entry.
                cmd.args([
                    "-e",
                    "const file = process.argv[1];
const loader = file.endsWith('ts') ? 'ts' : 'js';
new Bun.Transpiler({loader}).transformSync(await Bun.file(file).text());",
                ]);
            }
        }
        let out = crate::child::output(cmd.arg(file))?;
        if !out.status.success() {
            jobs::forward_to_stderr(&out)?;
            return Err(format!("syntax check failed for {} ({})", source.display(), out.status).into());
        }
        Ok(())
    }
}

fn is_typescript(file: &Path) -> bool {
    file.extension().is_some_and(|e| e == "ts" || e == "mts")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_types_only_before_node_enabled_it_by_default() {
        for v in ["18.20.8", "20.19.1", "22.5.0"] {
            assert!(node_flags(v, true).is_err());
            assert!(!node_flags(v, false).unwrap());
        }
        for v in ["22.6.0", "22.17.1", "23.5.0"] {
            assert!(node_flags(v, true).unwrap());
        }
        for v in ["22.18.0", "23.6.0", "24.0.0", "26.0.0"] {
            assert!(!node_flags(v, true).unwrap());
        }
    }
}
