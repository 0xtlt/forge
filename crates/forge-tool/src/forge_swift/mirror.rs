//! A copy of swiftc's toolchain made of links, whose `swift-frontend` is forge.
//!
//! swiftc's driver runs one program for every step of its plan. With
//! `-driver-use-frontend-path` that is the one in the copy, and what the driver
//! looks for around it (the other tools, the standard library, Clang's headers)
//! is where it would be in the toolchain. The driver may be a process of its
//! own or part of SwiftPM's build system, which gives the programs it runs
//! nothing of its own environment: what forge needs is in a file of the copy.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write as _};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _, symlink};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::hash::Hasher;
use crate::ir_front_end::Mode;
use crate::store;

/// The option of swiftc's driver that names the frontend it runs.
pub(super) const DRIVER_OPTION: &str = "-driver-use-frontend-path";
/// The file name of the frontend, the toolchain's and the one standing in.
pub(super) const FRONTEND: &str = "swift-frontend";
/// The link to the toolchain's frontend.
const REAL: &str = "frontend";
const SETTINGS: &str = "settings";
const LOG: &str = "log";
/// How long a copy stays without a use.
const UNUSED: Duration = Duration::from_secs(30 * 24 * 3600);

/// What the frontend of a copy is asked to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    /// `cache` or `forge`.
    pub(super) mode: Mode,
    pub(super) embed_ir: bool,
    /// With `-g`, Forge's code has line tables only. Without this, the
    /// frontend compiles what has debug information.
    pub(super) line_tables: bool,
    /// The caller verified that the driver will link the primary objects.
    pub(super) driver_link: bool,
    /// Whether to say what is done, in the file [`Mirror::said`] reads.
    pub(super) log: bool,
    /// The variables forge reads, for an environment without them.
    pub(super) env: Vec<(String, String)>,
}

impl Settings {
    pub(super) fn new(mode: Mode, embed_ir: bool) -> Settings {
        Settings { mode, embed_ir, line_tables: false, driver_link: false, log: false, env: Vec::new() }
    }

    /// With the variables of this environment.
    pub(super) fn keep_env(&mut self) {
        let vars = std::env::vars_os().filter_map(|(name, value)| Some((name.into_string().ok()?, value.into_string().ok()?)));
        self.env = vars.filter(|(name, _)| kept(name)).collect();
        self.env.sort_unstable();
    }

    fn fields(&self) -> Vec<(&str, &str)> {
        let flag = |on: bool| if on { "1" } else { "0" };
        let mut fields = vec![
            ("mode", self.mode.name()),
            ("embed-ir", flag(self.embed_ir)),
            ("line-tables", flag(self.line_tables)),
            ("driver-link", flag(self.driver_link)),
            ("log", flag(self.log)),
        ];
        fields.extend(self.env.iter().map(|(name, value)| (name.as_str(), value.as_str())));
        fields
    }

    fn to_bytes(&self) -> Vec<u8> {
        self.fields().iter().flat_map(|(name, value)| format!("{name}={value}\0").into_bytes()).collect()
    }

    fn from_bytes(bytes: &[u8]) -> Option<Settings> {
        let text = std::str::from_utf8(bytes).ok()?.strip_suffix('\0')?;
        let mut fields: BTreeMap<&str, &str> = text.split('\0').map(|line| line.split_once('=')).collect::<Option<_>>()?;
        let mut flag = |name: &str| match fields.remove(name)? {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        };
        let (embed_ir, line_tables, log) = (flag("embed-ir")?, flag("line-tables")?, flag("log")?);
        let driver_link = flag("driver-link")?;
        let mode = Mode::from_name(fields.remove("mode")?)?;
        let env = fields.into_iter().map(|(name, value)| (name.to_string(), value.to_string())).collect();
        Some(Settings { mode, embed_ir, line_tables, driver_link, log, env })
    }
}

/// Whether the frontend of a copy needs the variable. (Not those that are
/// secrets: the settings are in a file.)
fn kept(name: &str) -> bool {
    name == "HOME" || (name.starts_with("FORGE_") && !crate::s3::is_s3_env(name))
}

/// A copy of a toolchain.
pub(super) struct Mirror {
    root: PathBuf,
}

impl Mirror {
    /// Makes, or brings up to date, the copy of the toolchain with the
    /// frontend `real`, in a directory of `parent`. Its name changes with what
    /// changes the code forge makes: a build system that looks at the commands
    /// only then compiles again.
    pub(super) fn make(parent: &Path, real: &Path, settings: &Settings) -> io::Result<Mirror> {
        Self::make_tool(parent, real, settings, false)
    }

    /// The SwiftPM driver mirror keeps the original frontend and intercepts
    /// only compiler queries. It has no connection to the package's log.
    #[cfg(target_os = "macos")]
    pub(super) fn driver(real: &Path) -> io::Result<Mirror> {
        let mut mirror = Self::make_tool(&store::forge_home().join("cache/swift-tools"), real, &Settings::new(Mode::Cache, false), true)?;
        // SwiftPM uses the canonical directory when generating plugin paths.
        mirror.root = mirror.root.canonicalize()?;
        Ok(mirror)
    }

    fn make_tool(parent: &Path, real: &Path, settings: &Settings, driver: bool) -> io::Result<Mirror> {
        let usr = super::swift_prefix(real).ok_or_else(|| io::Error::other(format!("{} is in no toolchain (PREFIX/bin/{FRONTEND})", real.display())))?;
        let forge = std::env::current_exe()?.canonicalize()?;
        let mut h = Hasher::derive_key("forge swift mirror");
        h.field(crate::ir_front_end::salt("forge swift mirror salt").ok_or_else(|| io::Error::other("no digest of forge itself"))?);
        h.field(forge.as_os_str().as_encoded_bytes());
        h.field(real.as_os_str().as_encoded_bytes());
        h.field([settings.mode as u8, settings.embed_ir as u8, settings.line_tables as u8, settings.driver_link as u8]);
        let hash = h.hex();
        let root = if driver { parent.join(format!("forge-{}.xctoolchain", &hash[..16])) } else { parent.join(&hash[..16]) };
        let stand_in = if driver { "swiftc" } else { FRONTEND };
        let bin = root.join("usr/bin");
        fs::create_dir_all(&bin)?;
        for (from, to) in [(usr.to_path_buf(), root.join("usr")), (usr.join("bin"), bin.clone())] {
            for entry in fs::read_dir(from)? {
                let entry = entry?;
                // System prefixes such as /usr contain many unrelated tools.
                if super::toolchain_of(real).is_none() {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    if !matches!(&*name, "lib" | "libexec" | "include" | "share" | "clang" | "clang++" | "ld" | "ld.lld" | "lld" | "ar")
                        && !name.starts_with("swift")
                        && !name.starts_with("llvm-")
                    {
                        continue;
                    }
                }
                if entry.file_name() != "bin" && entry.file_name() != stand_in {
                    link(&entry.path(), &to.join(entry.file_name()))?;
                }
            }
        }
        link(real, &root.join(REAL))?;
        let mirror = Mirror { root };
        mirror.write(SETTINGS, &settings.to_bytes())?;
        if settings.log {
            mirror.write(LOG, b"")?;
        }
        // Last: the copy is complete once it has its entry point.
        if driver {
            // SwiftPM finds TestingMacros relative to the resolved swiftc.
            // A symlink straight to forge loses the compiler's library path.
            const SCRIPT: &[u8] = b"#!/bin/sh\nexec \"${0%/*}/forge-swiftc\" \"$@\"\n";
            link(&forge, &bin.join("forge-swiftc"))?;
            let entry = bin.join(stand_in);
            if !fs::symlink_metadata(&entry).is_ok_and(|md| md.is_file() && md.permissions().mode() & 0o100 != 0 && md.len() == SCRIPT.len() as u64)
                || fs::read(&entry).as_deref().ok() != Some(SCRIPT)
            {
                mirror.write_mode("usr/bin/swiftc", SCRIPT, 0o700)?;
            }
        } else {
            link(&forge, &bin.join(stand_in))?;
        }
        mirror.remove_old_siblings();
        Ok(mirror)
    }

    /// Removes the copies next to this one that nothing used for a month: those
    /// of older versions of forge. (Their settings are written at each use.)
    fn remove_old_siblings(&self) {
        let Some(entries) = self.root.parent().and_then(|parent| fs::read_dir(parent).ok()) else { return };
        for dir in entries.flatten().map(|entry| entry.path()).filter(|dir| *dir != self.root) {
            let used = fs::metadata(dir.join(SETTINGS)).and_then(|m| m.modified());
            if used.is_ok_and(|at| at.elapsed().is_ok_and(|age| age > UNUSED)) && fs::symlink_metadata(dir.join(REAL)).is_ok_and(|m| m.is_symlink()) {
                let _ = fs::remove_dir_all(dir);
            }
        }
    }

    /// The copy `frontend`, the path forge was run as, is in.
    pub(super) fn of(frontend: &Path) -> Option<Mirror> {
        let root = frontend.parent().filter(|bin| bin.ends_with("usr/bin"))?.ancestors().nth(2)?;
        Some(Mirror { root: root.to_path_buf() })
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    /// The frontend for swiftc's driver.
    pub(super) fn frontend(&self) -> PathBuf {
        self.root.join("usr/bin").join(FRONTEND)
    }

    /// The toolchain's frontend.
    pub(super) fn real(&self) -> io::Result<PathBuf> {
        fs::read_link(self.root.join(REAL))
    }

    pub(super) fn settings(&self) -> Option<Settings> {
        Settings::from_bytes(&fs::read(self.root.join(SETTINGS)).ok()?)
    }

    /// Adds a line to what [`Mirror::said`] gives. (One write: several
    /// frontends run at once.)
    pub(super) fn say(&self, line: &str) {
        if let Ok(mut log) = fs::OpenOptions::new().append(true).open(self.root.join(LOG)) {
            let _ = log.write_all(format!("{line}\n").as_bytes());
        }
    }

    /// What the frontends said since the copy was made or brought up to date.
    pub(super) fn said(&self) -> String {
        fs::read(self.root.join(LOG)).map(|log| String::from_utf8_lossy(&log).into_owned()).unwrap_or_default()
    }

    fn write(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.write_mode(name, bytes, 0o600)
    }

    fn write_mode(&self, name: &str, bytes: &[u8], mode: u32) -> io::Result<()> {
        let path = self.root.join(name);
        let temp = store::temp_sibling(&path);
        let written = fs::OpenOptions::new().write(true).create_new(true).mode(mode).open(&temp).and_then(|mut file| file.write_all(bytes));
        written.and_then(|()| fs::rename(&temp, &path)).inspect_err(|_| {
            let _ = fs::remove_file(&temp);
        })
    }
}

/// Makes `at` a link to `target`, if it is not one.
fn link(target: &Path, at: &Path) -> io::Result<()> {
    if fs::read_link(at).is_ok_and(|there| there == target) {
        return Ok(());
    }
    let temp = store::temp_sibling(at);
    symlink(target, &temp)?;
    fs::rename(&temp, at).inspect_err(|_| {
        let _ = fs::remove_file(&temp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_their_file() {
        let env = vec![("FORGE_STORE".to_string(), "/a b=c\nd".to_string()), ("HOME".to_string(), String::new())];
        let settings = Settings { mode: Mode::Forge, embed_ir: true, line_tables: false, driver_link: true, log: true, env };
        assert_eq!(Settings::from_bytes(&settings.to_bytes()), Some(settings.clone()));
        for bad in [&b""[..], b"mode=forge\0", b"mode=forge", b"mode=on\0embed-ir=1\0line-tables=0\0log=0\0", b"mode=forge\0embed-ir=2\0line-tables=0\0log=0\0"] {
            assert_eq!(Settings::from_bytes(bad), None);
        }
        assert!(kept("FORGE_STORE") && kept("HOME") && !kept("PATH"));
        assert!(!kept("FORGE_STORE_S3_SECRET_ACCESS_KEY") && !kept("__FORGE_SESSION"));
    }

    #[test]
    fn linux_prefix_keeps_its_tools_outside_the_mirror() {
        let dir = store::test_dir("swift-prefix").canonicalize().unwrap();
        for name in ["bin/swift-frontend", "bin/clang", "bin/swift-autolink-extract", "bin/unrelated", "lib/swift/linux/Swift.swiftmodule"] {
            let path = dir.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, name).unwrap();
        }
        let real = dir.join("bin/swift-frontend");
        let mirror = Mirror::make(&dir.join("m"), &real, &Settings::new(Mode::Cache, false)).unwrap();
        let bin = mirror.frontend().parent().unwrap().to_path_buf();
        assert_eq!(mirror.real().unwrap(), real);
        assert_eq!(fs::read_to_string(bin.join("swift-autolink-extract")).unwrap(), "bin/swift-autolink-extract");
        assert_eq!(fs::read_to_string(bin.join("../lib/swift/linux/Swift.swiftmodule")).unwrap(), "lib/swift/linux/Swift.swiftmodule");
        assert!(!bin.join("unrelated").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_copy_has_everything_where_the_toolchain_has_it() {
        let dir = store::test_dir("forge-swift-mirror").canonicalize().unwrap();
        for file in ["t/usr/bin/swift-frontend", "t/usr/bin/clang", "t/usr/lib/swift/x", "t/usr/share/y"] {
            fs::create_dir_all(dir.join(file).parent().unwrap()).unwrap();
            fs::write(dir.join(file), file).unwrap();
        }
        symlink("swift-frontend", dir.join("t/usr/bin/swiftc")).unwrap();
        let real = dir.join("t/usr/bin/swift-frontend");
        let settings = Settings { mode: Mode::Cache, embed_ir: false, line_tables: true, driver_link: false, log: true, env: Vec::new() };
        let mirror = Mirror::make(&dir.join("m"), &real, &settings).unwrap();
        for (file, text) in [("clang", "t/usr/bin/clang"), ("swiftc", "t/usr/bin/swift-frontend"), ("../lib/swift/x", "t/usr/lib/swift/x"), ("../share/y", "t/usr/share/y")] {
            assert_eq!(fs::read_to_string(mirror.root().join("usr/bin").join(file)).unwrap(), text);
        }
        let again = Mirror::of(&mirror.frontend()).unwrap();
        assert_eq!((again.root(), again.real().unwrap(), again.settings()), (mirror.root(), real.clone(), Some(settings.clone())));
        assert_eq!(fs::read_link(mirror.frontend()).unwrap(), std::env::current_exe().unwrap().canonicalize().unwrap());
        again.say("one");
        again.say("two");
        assert_eq!(mirror.said(), "one\ntwo\n");
        // The same settings give the same place, and a log of their own.
        let same = Mirror::make(&dir.join("m"), &real, &settings).unwrap();
        assert_eq!((same.root(), same.said().as_str()), (mirror.root(), ""));
        let quiet = Settings { log: false, env: vec![("HOME".into(), "/h".into())], ..settings.clone() };
        let quiet = Mirror::make(&dir.join("m"), &real, &quiet).unwrap();
        assert_eq!(quiet.root(), mirror.root());
        let link = Mirror::make(&dir.join("m"), &real, &Settings { driver_link: true, ..settings.clone() }).unwrap();
        assert_ne!(link.root(), mirror.root());
        let other = Mirror::make(&dir.join("m"), &real, &Settings { mode: Mode::Forge, ..settings.clone() }).unwrap();
        assert_ne!(other.root(), mirror.root());
        assert!(Mirror::make(&dir.join("m"), &dir.join("t/usr/lib/swift/x"), &settings).is_err());
        assert!(Mirror::of(Path::new("swift-frontend")).is_none());
        // Only what nothing used for long goes.
        let old = std::time::SystemTime::now() - 2 * UNUSED;
        fs::File::options().write(true).open(other.root().join(SETTINGS)).unwrap().set_modified(old).unwrap();
        fs::create_dir(dir.join("m/else")).unwrap();
        Mirror::make(&dir.join("m"), &real, &settings).unwrap();
        assert!(!other.root().exists() && mirror.root().exists() && dir.join("m/else").exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
