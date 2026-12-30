//! Reuse successful, silent Go driver and tool descriptions. No build
//! actions live here. cmd/go still computes every action ID, and the
//! overlay compiler and the staged objects keep their own integrity checks.
use super::{NEXT_TOOLEXEC_ENV, env_var, overlay::GoEnv};
use crate::hash::{self, Hasher};
use crate::ir_front_end::{program_digest, write_object};
use crate::store;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) struct Probe {
    slot: PathBuf,
    key: String,
}

impl Probe {
    // At most one entry per command. A record moved between commands or
    // left by a different tool must be a miss, including a torn write.
    fn read(&self) -> Option<String> {
        let record = fs::read_to_string(&self.slot).ok()?;
        let (digest, body) = record.split_once('\n')?;
        let (key, answer) = body.split_once('\n')?;
        (key == self.key && hash::matches(body.as_bytes(), digest)).then(|| answer.to_string())
    }

    fn keep(&self, answer: &str, current: Option<Self>) {
        if current.is_some_and(|p| p.key == self.key && p.slot == self.slot) && store::create_private_dir_all(self.slot.parent().unwrap()).is_ok() {
            let body = format!("{}\n{answer}", self.key);
            let record = format!("{}\n{body}", hash::hex_of(body.as_bytes()));
            let _ = write_object(&self.slot, record.as_bytes());
        }
    }

    fn new(exe: &Path, root: &Path, name: &str) -> Option<Self> {
        if !root.is_absolute() || !root.join("pkg/tool").is_dir() {
            return None;
        }
        let md = fs::symlink_metadata(exe).ok()?;
        if !md.is_file() || md.permissions().mode() & 0o111 == 0 {
            return None;
        }
        // Exclude scripts and non-Go launchers. Go tools have a native
        // Mach-O header with a Go build information section.
        let mut header = [0; 8192];
        fs::File::open(exe).ok()?.read_exact(&mut header).ok()?;
        if !header.starts_with(&[0xcf, 0xfa, 0xed, 0xfe, 12, 0, 0, 1]) || memchr::memmem::find(&header, b"__go_buildinfo\0").is_none() {
            return None;
        }
        let mut h = Hasher::derive_key("forge go local tool query v1");
        h.field(name);
        h.field(exe.as_os_str().as_encoded_bytes());
        h.field(program_digest(exe)?);
        h.field(fs::read(root.join("go.env")).ok()?);
        h.field(fs::read(root.join("VERSION")).ok()?);
        let mut settings = Vec::new();
        for (k, v) in env::vars_os() {
            let key = k.as_encoded_bytes();
            if key.starts_with(b"DYLD_") || key.starts_with(b"TESTGO") {
                return None;
            }
            if key.starts_with(b"GO") || key.starts_with(b"CGO") || key == b"PATH" {
                settings.push((k, v));
            }
        }
        settings.sort_unstable();
        for (k, v) in settings {
            h.field(k.as_encoded_bytes());
            h.field(v.as_encoded_bytes());
        }
        let slot = store::forge_home().join("go-overlays").join(format!("{name}.query"));
        Some(Self { slot, key: h.hex() })
    }
}

pub(super) struct Driver {
    probe: Probe,
    root: PathBuf,
}

fn module_key(cwd: &Path, probe: &str) -> Option<String> {
    let file = store::open_regular(&cwd.join("go.mod")).ok()?;
    let mut bytes = Vec::new();
    file.take((1 << 20) + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 1 << 20 {
        return None;
    }
    let mut key = Hasher::derive_key("forge go local module query v1");
    key.field(probe);
    key.field(cwd.as_os_str().as_encoded_bytes());
    key.field(bytes);
    Some(key.hex())
}

impl Driver {
    pub(super) fn local(cmd: &Command) -> Option<Self> {
        if env_var("GOENV").as_deref() != Some("off") || cmd.get_args().next()? != "env" {
            return None;
        }
        let mut driver = Self::installed()?;
        if env_var("GOTOOLCHAIN").as_deref() != Some("local") {
            // With workspaces disabled, no -C, flags or network access,
            // the current module is the only project input to automatic
            // selection. Cache only a real local answer to this exact probe.
            if !matches!(env_var("GOTOOLCHAIN").as_deref(), None | Some("auto"))
                || env_var("GOWORK").as_deref() != Some("off")
                || env_var("GOPROXY").as_deref() != Some("off")
                || env_var("GOFLAGS").is_some()
                || env_var("GO111MODULE").is_some()
            {
                return None;
            }
            let cwd = env::current_dir().ok()?;
            driver.probe.key = module_key(&cwd, &driver.probe.key)?;
        }
        Some(driver)
    }

    pub(super) fn installed_root() -> Option<PathBuf> {
        Some(Self::installed()?.root)
    }

    pub(super) fn receipt_root(version: &str) -> Option<PathBuf> {
        if env_var("GOTOOLCHAIN").as_deref() == Some("local") {
            return Self::installed_root();
        }
        let driver = Self::local(Command::new("go").arg("env"))?;
        (driver.read()?.version == version).then_some(driver.root)
    }

    fn installed() -> Option<Self> {
        let found = env::split_paths(&env::var_os("PATH")?).map(|dir| dir.join("go")).find(|p| p.is_file())?;
        let exe = found.canonicalize().ok()?;
        let root = exe.parent()?.parent()?.to_owned();
        if exe != root.join("bin/go") || env::var_os("GOROOT").is_some_and(|v| Path::new(&v) != root) {
            return None;
        }
        // os.Executable can name a symlink. A new pkg/tool above it
        // would change the GOROOT selected by cmd/go before resolution.
        for dir in found.ancestors().skip(2).take(2) {
            if dir.join("pkg/tool").is_dir() && dir.canonicalize().ok()? != root {
                return None;
            }
        }
        Some(Self { probe: Probe::new(&exe, &root, "env")?, root })
    }

    pub(super) fn read(&self) -> Option<GoEnv> {
        let result = GoEnv::parse(self.probe.read()?.as_bytes()).ok()?;
        (result.goroot == self.root).then_some(result)
    }

    pub(super) fn keep(&self, cmd: &Command, result: &GoEnv, text: &[u8]) {
        if result.goroot == self.root
            && let Ok(answer) = std::str::from_utf8(text)
        {
            self.probe.keep(answer, Self::local(cmd).map(|p| p.probe));
        }
    }
}

pub(super) fn stock_root() -> Option<PathBuf> {
    if env::vars_os().any(|(k, _)| k.as_encoded_bytes().starts_with(b"DYLD_"))
        || env_var("GOOS").is_some_and(|s| s != "darwin")
        || env_var("GOARCH").is_some_and(|s| s != "arm64")
        || env_var("GOEXPERIMENT").is_some()
    {
        return None;
    }
    // Identify a direct installation, never a cached go env answer.
    // In automatic mode the selected GOROOT must also match before
    // replacing cmd/go. A user settings file keeps the original driver.
    if env::var_os("GOTOOLCHAIN").is_some_and(|s| s != "auto" && s != "local")
        || env::var_os("GOENV").is_some_and(|s| s != "off")
        || (env::var_os("GOENV").is_none() && !super::go_env_file(&env_var).is_some_and(|path| path.try_exists().is_ok_and(|exists| !exists)))
    {
        return None;
    }
    let root = Driver::installed_root()?;
    super::relink::supported(fs::read_to_string(root.join("VERSION")).ok()?.lines().next()?).then_some(root)
}

fn tool(path: &Path, name: &str) -> Option<Probe> {
    let root = PathBuf::from(env::var_os("GOROOT")?);
    if !matches!(name, "compile" | "asm" | "link") || path != root.join("pkg/tool/darwin_arm64").join(name) || env_var(NEXT_TOOLEXEC_ENV).is_some() {
        return None;
    }
    Probe::new(path, &root, name)
}

pub(super) fn version(path: &Path, name: &str) -> Option<i32> {
    let probe = tool(path, name)?;
    if let Some(line) = probe.read() {
        return Some(i32::from(io::stdout().write_all(line.as_bytes()).is_err()));
    }
    let out = Command::new(path).arg("-V=full").output().ok()?;
    if out.status.success()
        && out.stderr.is_empty()
        && let Ok(line) = std::str::from_utf8(&out.stdout)
        && line.starts_with(&format!("{name} version go1."))
        && line.lines().count() == 1
    {
        probe.keep(line, tool(path, name));
    }
    let _ = io::stderr().write_all(&out.stderr);
    let _ = io::stdout().write_all(&out.stdout);
    Some(super::exit_code(out.status))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auto_selection_follows_the_entire_local_module() {
        let dir = crate::private_tmp::PrivateDir::new("go-module-probe").unwrap();
        let module = dir.path().join("go.mod");
        let probe = || module_key(dir.path(), "go");
        assert!(probe().is_none());
        fs::write(&module, "module m\n\ngo 1.27.5\n").unwrap();
        let local = probe().unwrap();
        let time = module.metadata().unwrap().modified().unwrap();
        fs::write(&module, "module m\n\ngo 1.28.0\n").unwrap();
        fs::File::open(&module).unwrap().set_modified(time).unwrap();
        assert_ne!(local, probe().unwrap());
        fs::write(&module, "module m\n\ngo 1.27.5\n").unwrap();
        assert_eq!(local, probe().unwrap());
        fs::write(&module, "module m\n\ngo 1.27.5\ntoolchain go1.28.0\n").unwrap();
        assert_ne!(local, probe().unwrap());
        fs::remove_file(&module).unwrap();
        std::os::unix::fs::symlink("missing", &module).unwrap();
        assert!(probe().is_none());
    }

    #[test]
    fn only_a_stable_matching_query_can_supply_a_version() {
        let dir = crate::private_tmp::PrivateDir::new("go-query").unwrap();
        let make = |key: &str| Probe { slot: dir.path().join("tool.query"), key: key.to_owned() };
        let p = make("first");
        p.keep("old", Some(make("other")));
        assert!(p.read().is_none());
        p.keep("real", Some(make("first")));
        assert_eq!(p.read().as_deref(), Some("real"));
        assert!(make("other").read().is_none());
        let text = fs::read_to_string(&p.slot).unwrap().replace("real", "fake");
        fs::write(&p.slot, text).unwrap();
        assert!(p.read().is_none());
    }
}
