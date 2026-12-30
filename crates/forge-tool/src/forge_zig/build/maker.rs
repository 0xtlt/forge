//! Compile the standalone 0.17.1 build runner from the SDK, with its own
//! host settings and cache. No project build step has run at this point.
pub(super) mod ir;

use super::super::{image, probes};
use super::{Command, End, Exit, Input, Kind, Path, PathBuf, Say, Signals, Unit, fs, hash, messages};
use std::hash::{BuildHasher, RandomState};
use std::os::unix::fs::PermissionsExt;

pub(super) fn command(compiler: &probes::Toolchain, dir: &Path, stand_in: &str, say: Say) -> Option<Command> {
    // Limit this to installations whose compiler and library are pinned
    // together. Keep the normal launcher with custom SDKs and full Debug.
    if compiler.version != "0.17.1" || !super::debug_lines() || !image::native_environment() {
        return None;
    }
    let zig = Path::new(&compiler.zig_exe);
    probes::apple::key(&Command::new(zig), "maker")?;
    let lib = Path::new(&compiler.lib_dir);
    if zig.parent()?.join("lib") != lib {
        return None;
    }
    let global = compiler.global_cache_dir.as_deref()?;
    if !Path::new(global).is_absolute() || global.contains('\\') {
        return None;
    }
    let source = lib.join("compiler/Maker.zig");
    if !fs::symlink_metadata(&source).ok()?.is_file() {
        return None;
    }
    let cache = dir.join("host");
    fs::create_dir_all(&cache).ok()?;
    let args = [
        // Use the portable standard library in the SDK binary alone.
        // configurer and every project target still select their own CPU.
        "-mcpu=generic".into(),
        "-Osafe".into(),
        "-fstrip".into(),
        format!("-Mroot={}", source.to_str()?),
        "--cache-dir".into(),
        cache.to_str()?.into(),
        "--global-cache-dir".into(),
        global.into(),
        "--build-root".into(),
        source.parent()?.to_str()?.into(),
        "--zig-lib-dir".into(),
        compiler.lib_dir.clone(),
        "--name".into(),
        "maker".into(),
        "--listen=-".into(),
    ];
    let unit = Unit::parse_step(Kind::Exe, &args, false, Input::Sdk).ok()?;
    let _signals = Signals::catch();
    let End::Answer(output) = unit.build(zig, &|what| say.line(what)) else { return None };
    let Some(program) = executable(&cache, &output) else {
        say.line(format_args!("maker: using zig's launcher after an unrecognized SDK link"));
        return None;
    };
    // This is the build graph's scheduling seed. A later --seed supplied
    // by the user overrides it, just as on a direct invocation.
    let seed = RandomState::new().hash_one(()) as u32;
    let mut cmd = Command::new(program);
    cmd.arg("build").arg(format!("--zig-lib={}", compiler.lib_dir)).arg(format!("--zig={stand_in}"));
    cmd.arg(format!("--global-cache={global}")).arg(format!("--seed=0x{seed:x}"));
    Some(cmd)
}

fn executable(cache: &Path, output: &Exit) -> Option<PathBuf> {
    if !output.status.success() || !output.stderr.is_empty() {
        return None;
    }
    let parts = messages(&output.stdout)?;
    let [(0, b"0.17.1"), (13, [0x4c]), (6, inputs), (2, [0 | 1, digest @ ..]), (1, errors)] = parts.as_slice() else { return None };
    if inputs.is_empty() || digest.len() != 16 || **errors != [0; 8] {
        return None;
    }
    let path = cache.join("o").join(hash::hex(digest)).join("maker");
    let file = fs::symlink_metadata(&path).ok()?;
    (file.is_file() && file.permissions().mode() & 0o111 != 0).then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::{fs::symlink, process::ExitStatusExt};
    use std::process::ExitStatus;

    #[test]
    fn only_a_complete_silent_sdk_link_can_start_the_build_runner() {
        let reply = |flags: u8, size: usize| {
            let msg = |tag: u32, body: &[u8]| [&tag.to_le_bytes()[..], &(body.len() as u32).to_le_bytes(), body].concat();
            let stdout =
                [msg(0, b"0.17.1"), msg(13, &[0x4c]), msg(6, b"\x03forge/maker.o"), msg(2, &[&[flags][..], &vec![1; size]].concat()), msg(1, &[0; 8])].concat();
            Exit { status: ExitStatus::from_raw(0), stdout, stderr: vec![] }
        };
        let temp = crate::private_tmp::PrivateDir::new("maker").unwrap();
        let cache = temp.path();
        let dir = cache.join("o").join("01".repeat(16));
        fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("maker");
        let probe = |out: &Exit| executable(cache, out);
        let mut good = reply(0, 16);
        assert!(probe(&good).is_none());
        fs::write(&exe, b"test").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(probe(&good).is_none());
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(probe(&good), Some(exe.clone()));
        assert_eq!(probe(&reply(1, 16)), Some(exe.clone()));
        assert!(probe(&reply(2, 16)).is_none());
        assert!(probe(&reply(0, 15)).is_none());
        good.stderr.push(1);
        assert!(probe(&good).is_none());
        good.stderr.clear();
        good.stdout.pop();
        assert!(probe(&good).is_none());
        fs::rename(&exe, dir.join("other")).unwrap();
        symlink("other", exe).unwrap();
        assert!(probe(&reply(0, 16)).is_none());
    }
}
