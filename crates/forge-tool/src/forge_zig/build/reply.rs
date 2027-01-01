//! Reuse a silent, native Zig link while the exact linked image still
//! exists in Zig's cache. Nothing here creates or replaces an executable.
use super::super::{image, probes};
use super::{Exit, Hasher, Kind, Path, SystemTime, Unit, fs, hash, input_files, messages, write_object};
use crate::store::FileIdentity;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Component;
use std::process::{Command, ExitStatus};

const LIMIT: usize = 128 * 1024;

/// No C sources, libraries, response files, cross targets or extra outputs.
/// Paths on module options have already been removed by the stand-in.
fn eligible(unit: &Unit) -> bool {
    if unit.kind != Kind::Exe
        || unit.name.is_empty()
        || !unit.name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
        || matches!(unit.name.as_str(), "." | "..")
    {
        return false;
    }
    let mut args = unit.link.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--dep" | "--cache-dir" | "--global-cache-dir" | "--zig-lib-dir" | "--name" | "--build-root" => {
                if args.next().is_none_or(|value| value.starts_with('@')) {
                    return false;
                }
            }
            "-mcpu=generic" | "-fstrip" if unit.input == super::Input::Sdk => {}
            "--listen=-" | "-fsingle-threaded" | "-fno-sanitize-c" => {}
            _ if arg.strip_prefix("-O").and_then(super::Level::of).is_some() => {}
            _ if arg.starts_with("-M") && !arg.contains('=') => {}
            _ => return false,
        }
    }
    true
}

// Zig 0.17 also reports generated builtin modules from the global cache.
// Only this exact location is eligible, and its identity is checked below.
fn builtin(path: &str) -> bool {
    path.strip_prefix("b/").and_then(|p| p.strip_suffix("/builtin.zig"))
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(super) struct Link<'a> {
    unit: &'a Unit,
    object: &'a Path,
    base: String,
    started: SystemTime,
}

impl<'a> Link<'a> {
    pub(super) fn new(unit: &'a Unit, zig: &Path, object: &'a Path, key: &str) -> Option<Self> {
        if !eligible(unit) || !image::native_environment() {
            return None;
        }
        let real = zig.canonicalize().ok()?;
        if real.parent()?.join("lib") != unit.lib_dir {
            return None;
        }
        let mut h = Hasher::derive_key("forge zig build native link v1");
        h.field(key);
        h.field(real.as_os_str().as_encoded_bytes());
        h.field(probes::apple::key(&Command::new(real), "link")?);
        h.field(std::env::var_os("PATH")?.as_encoded_bytes());
        h.field(object.as_os_str().as_encoded_bytes());
        for arg in &unit.link {
            h.field(arg);
        }
        h.field([]);
        image::sdk_key(&mut h, &image::sdk()?)?;
        Some(Self { unit, object, base: h.hex(), started: SystemTime::now() })
    }

    /// The object already passed content verification in place or restore.
    /// Require every file from the compiler distribution to have the same
    /// identity, including ctime, as at the successful link.
    fn signature(&self, reply: &[u8]) -> Option<String> {
        let parts = messages(reply)?;
        // Server.Message.Config in 0.17.1: executable, dynamic, libc, PIE.
        // Reject new versions, unknown flags and any additional messages.
        let (modern, files, digest) = match parts.as_slice() {
            [(0, b"0.16.0"), (6, files), (2, [0, digest @ ..]), (1, errors)] if **errors == [0; 8] => (false, files, digest),
            [(0, b"0.17.1"), (13, [0x4c]), (6, files), (2, [0 | 1, digest @ ..]), (1, errors)] if **errors == [0; 8] => (true, files, digest),
            _ => return None,
        };
        if digest.len() != 16 || files.split(|&b| b == 0).any(|p| p.len() < 2) {
            return None;
        }
        let mut h = Hasher::derive_key("forge zig build native reply v1");
        h.field(&self.base);
        h.field(reply);
        let mut found = false;
        for (prefix, path) in input_files(files) {
            if path.is_empty() || !Path::new(&path).components().all(|c| matches!(c, Component::Normal(_))) {
                return None;
            }
            let file = self.unit.resolve(prefix, &path)?;
            match prefix {
                1 => {}
                2 if !found && file == self.object => found = true,
                3 if modern && builtin(&path) => {}
                _ => return None,
            }
            let meta = fs::symlink_metadata(&file).ok()?;
            let id = FileIdentity::from_metadata(&meta)?;
            if !meta.is_file() || !id.settled(self.started) {
                return None;
            }
            h.field(id.stamp_string());
        }
        if !found {
            return None;
        }
        let exe = self.unit.local_cache.join("o").join(hash::hex(digest)).join(&self.unit.name);
        let md = fs::symlink_metadata(&exe).ok()?;
        if !md.is_file() || md.permissions().mode() & 0o111 == 0 || md.len() > 64 << 20 {
            return None;
        }
        let id = FileIdentity::from_metadata(&md)?;
        h.field(id.stamp_string());
        h.field(fs::read(&exe).ok()?);
        (FileIdentity::from_path(&exe) == Some(id)).then(|| h.hex())
    }

    pub(super) fn reuse(&self) -> Option<Exit> {
        let path = self.object.with_extension("link");
        if !fs::symlink_metadata(&path).ok()?.is_file() {
            return None;
        }
        let mut bytes = vec![];
        fs::File::open(path).ok()?.take((LIMIT + 1) as u64).read_to_end(&mut bytes).ok()?;
        if bytes.len() > LIMIT {
            return None;
        }
        let (expected, answer) = bytes.split_at_checked(64)?;
        if self.signature(answer)?.as_bytes() != expected {
            return None;
        }
        let mut stdout = answer.to_vec();
        // One EmitDigest with a 17-byte body followed by the empty bundle.
        let flags = stdout.len() - (17 + 8 + 8);
        stdout[flags] = 1;
        Some(Exit { status: ExitStatus::from_raw(0), stdout, stderr: vec![] })
    }

    pub(super) fn keep(&self, out: &Exit) {
        if out.stderr.is_empty()
            && out.stdout.len() <= LIMIT - 64
            && let Some(sig) = self.signature(&out.stdout)
        {
            let mut record = sig.into_bytes();
            record.extend_from_slice(&out.stdout);
            let _ = write_object(&self.object.with_extension("link"), &record);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::time::Duration;

    fn unit(extra: &str) -> Unit {
        let line = format!(
            "-OReleaseFast --dep lib -Mroot=a.zig -Mlib=b.zig {extra} --cache-dir cache --global-cache-dir global --zig-lib-dir zig/lib --name tool --listen=-"
        );
        Unit::parse(Kind::Exe, &line.split_whitespace().map(str::to_string).collect::<Vec<_>>(), false).unwrap()
    }

    #[test]
    fn only_a_pure_native_link_is_eligible() {
        assert!(eligible(&unit("")));
        let mut host = unit("-mcpu=generic -fstrip");
        assert!(!eligible(&host));
        host.input = super::super::Input::Sdk;
        assert!(eligible(&host));
        for flag in ["-Ofast", "-Osafe", "-Osmall", "-Odebug"] {
            assert!(eligible(&unit(flag)), "{flag}");
        }
        for arg in ["-lc", "-target aarch64-macos", "lib.a", "helper.c", "--sysroot /tmp", "-fcompiler-rt", "-L /lib", "--entitlements file"] {
            assert!(!eligible(&unit(arg)), "{arg}");
        }
    }

    fn answer(inputs: &[u8]) -> Exit {
        response(&[(0, b"0.16.0"), (6, inputs), (2, &[0; 17]), (1, &[0; 8])])
    }

    fn response(parts: &[(u32, &[u8])]) -> Exit {
        let mut stdout = Vec::new();
        for &(tag, body) in parts {
            stdout.extend_from_slice(&tag.to_le_bytes());
            stdout.extend_from_slice(&(body.len() as u32).to_le_bytes());
            stdout.extend_from_slice(body);
        }
        Exit { status: ExitStatus::from_raw(0), stdout, stderr: vec![] }
    }

    fn linked(tmp: &PrivateDir, optimize: &str) -> (Unit, std::path::PathBuf, std::path::PathBuf) {
        let mut u = unit(optimize);
        u.local_cache = tmp.path().join("cache");
        u.global_cache = tmp.path().join("global");
        u.lib_dir = tmp.path().join("lib");
        fs::create_dir_all(&u.lib_dir).unwrap();
        let lib = u.lib_dir.join("compiler_rt.zig");
        fs::write(&lib, b"source").unwrap();
        let dir = u.local_cache.join("o").join("0".repeat(32));
        fs::create_dir_all(&dir).unwrap();
        let object = u.local_cache.join("tool.o");
        fs::write(&object, b"object").unwrap();
        let exe = dir.join("tool");
        fs::write(&exe, b"linked").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        (u, object, exe)
    }

    #[test]
    fn replay_checks_the_config_and_generated_builtins() {
        let tmp = PrivateDir::new("zig-link").unwrap();
        let (u, object, _) = linked(&tmp, "-Ofast");
        let builtin = "b/0123456789abcdef0123456789abcdef/builtin.zig";
        let path = u.global_cache.join(builtin);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "original").unwrap();
        let current = Link { unit: &u, object: &object, base: "modern".into(), started: SystemTime::now() + Duration::from_secs(5) };
        let inputs = format!("\x03tool.o\0\x04{builtin}");
        let reply = |version: &[u8], config: &[u8], files: &[u8], flags: u8| {
            let mut emit = [0; 17];
            emit[0] = flags;
            response(&[(0, version), (13, config), (6, files), (2, &emit), (1, &[0; 8])])
        };
        for bad in [
            reply(b"0.17.2", &[0x4c], inputs.as_bytes(), 0),
            reply(b"0.17.1", &[0x4d], inputs.as_bytes(), 0),
            reply(b"0.17.1", &[0x4c], inputs.as_bytes(), 2),
            reply(b"0.17.1", &[0x4c], b"\x03tool.o\0\x04b/../builtin.zig", 0),
        ] {
            assert!(current.signature(&bad.stdout).is_none());
        }
        let cold = reply(b"0.17.1", &[0x4c], inputs.as_bytes(), 0);
        let warm = reply(b"0.17.1", &[0x4c], inputs.as_bytes(), 1);
        current.keep(&cold);
        assert_eq!(current.reuse().unwrap().stdout, warm.stdout);
        fs::write(&path, "modified").unwrap();
        assert!(current.reuse().is_none());
        current.keep(&warm);
        assert_eq!(current.reuse().unwrap().stdout, warm.stdout);
    }

    #[test]
    fn replay_needs_the_entire_answer_and_an_unchanged_image_and_library() {
        let tmp = PrivateDir::new("zig-link").unwrap();
        let (u, object, exe) = linked(&tmp, "");
        let lib = u.lib_dir.join("compiler_rt.zig");
        let mut link = Link { unit: &u, object: &object, base: "args".into(), started: SystemTime::now() + Duration::from_secs(5) };
        let response = answer(b"\x03tool.o\0\x02compiler_rt.zig");
        for bad in [b"\x02compiler_rt.zig\0".as_slice(), b"\x03tool.o\0\x02../object\0", b"\x03tool.o\0\x01file\0"] {
            assert!(link.signature(&answer(bad).stdout).is_none());
        }
        let mut noisy = response.clone();
        noisy.stderr.push(1);
        link.keep(&noisy);
        assert!(link.reuse().is_none());
        link.keep(&response);
        let hit = link.reuse().unwrap();
        let parts = messages(&hit.stdout).unwrap();
        assert_eq!(parts[2].1[0], 1);
        link.base.push('1');
        assert!(link.reuse().is_none());
        link.base.pop();
        let path = object.with_extension("link");
        let mut buf = fs::read(&path).unwrap();
        buf[0] ^= 1;
        fs::write(&path, buf).unwrap();
        assert!(link.reuse().is_none());
        link.keep(&response);
        let modified = lib.metadata().unwrap().modified().unwrap();
        fs::write(&lib, b"edited").unwrap();
        fs::File::options().write(true).open(&lib).unwrap().set_modified(modified).unwrap();
        assert!(link.reuse().is_none());
        link.keep(&response);
        assert!(link.reuse().is_some());
        fs::write(&exe, b"broken").unwrap();
        assert!(link.reuse().is_none());
        fs::remove_file(&exe).unwrap();
        assert!(link.reuse().is_none());
    }
}
