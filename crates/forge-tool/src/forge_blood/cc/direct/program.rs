//! Blood can repeat the same verbose linker lookup while computing its
//! plan and receipt. Let Clang answer once, within this private attempt.
//! A workspace shortcut also needs evidence of this exact resolution.
use crate::hash::Hasher;
use crate::ir_front_end::{exit_code, output, write_object};
use crate::native_cache::compiler_identity;
use crate::store::FileIdentity;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "x86_64-unknown-linux-gnu";

fn absent(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(e) if e.kind() == io::ErrorKind::NotFound)
}

// The driver can prefer a target-prefixed executable anywhere in its
// search list, then an unprefixed sibling or the GCC program directory.
// Only accept the first unambiguous executable on an absolute PATH.
fn unambiguous(real: &Path, program: &Path, path: &std::ffi::OsStr) -> Option<()> {
    let name = program.file_name()?.to_str()?;
    let prefixed = format!("{TARGET}-{name}");
    let mut found = false;
    let gcc = PathBuf::from("/usr/x86_64-linux-gnu/bin");
    for dir in [real.parent()?.to_owned(), gcc]
        .into_iter()
        .chain(std::env::split_paths(path))
    {
        if !dir.is_absolute() || !absent(&dir.join(&prefixed)) {
            return None;
        }
        let candidate = dir.join(name);
        if !found && !absent(&candidate) {
            if candidate != program {
                return None;
            }
            found = true;
        }
    }
    found.then_some(())
}

pub(in crate::forge_blood) fn key(clang: &Path, program: &Path) -> Option<String> {
    if !super::paired(clang, program) || super::super::opaque_env() {
        return None;
    }
    let mut h = Hasher::derive_key("forge blood host linker query v1");
    let real = clang.canonicalize().ok()?;
    let path = std::env::var_os("PATH")?;
    unambiguous(&real, program, &path)?;
    h.field(path.as_encoded_bytes());
    h.field(std::env::current_dir().ok()?.as_os_str().as_encoded_bytes());
    for name in [
        "HOME",
        "XDG_CONFIG_HOME",
        "CLANG_NO_DEFAULT_CONFIG",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "LANG",
        "LC_ALL",
        "LC_MESSAGES",
        "LC_CTYPE",
    ] {
        if let Some(value) = std::env::var_os(name) {
            h.field(name);
            h.field(value.as_encoded_bytes());
        }
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    let mut configs = vec![
        clang.parent()?.to_owned(),
        real.parent()?.to_owned(),
        PathBuf::from("/etc/clang"),
        home.join(".config/clang"),
    ];
    if let Some(config) = std::env::var_os("XDG_CONFIG_HOME") {
        configs.push(PathBuf::from(config).join("clang"));
    }
    for dir in configs {
        if !dir.is_absolute()
            || [
                "clang.cfg",
                "x86_64-unknown-linux-gnu.cfg",
                "x86_64-unknown-linux-gnu-clang.cfg",
            ]
            .iter()
            .any(|name| !absent(&dir.join(name)))
        {
            return None;
        }
    }
    for tool in [clang, program] {
        let md = fs::metadata(tool).ok()?;
        let id = FileIdentity::from_metadata(&md)?;
        if !md.is_file() || md.mode() & 0o111 == 0 || !super::elf(tool) {
            return None;
        }
        h.field(tool.as_os_str().as_encoded_bytes());
        h.field(id.stamp_string());
        h.field(compiler_identity(tool)?);
        if FileIdentity::from_path(tool)? != id {
            return None;
        }
    }
    Some(format!("program-{}", h.hex()))
}

fn verified(verbose: &[u8], clang: &Path) -> bool {
    if verbose.len() > 65536 {
        return false;
    }
    let Ok(text) = std::str::from_utf8(verbose) else {
        return false;
    };
    let Ok(real) = clang.canonicalize() else {
        return false;
    };
    let Some(parent) = real.parent() else {
        return false;
    };
    // A configured driver can add search paths or read other files.
    text.lines()
        .any(|l| l == "Target: x86_64-unknown-linux-gnu")
        && text.lines().any(|l| {
            l.strip_prefix("InstalledDir: ")
                .is_some_and(|d| Path::new(d) == parent)
        })
        && !text.lines().any(|l| {
            l.starts_with("Configuration file:")
                || l.contains("configuration file directory:")
                || l.contains("warning:")
                || l.contains("error:")
        })
}

fn accepted(clang: &Path, program: &Path, name: &str, result: &std::process::Output) -> bool {
    result.status.success()
        && result.stdout == format!("{}\n", program.display()).as_bytes()
        && verified(&result.stderr, clang)
        && key(clang, program).as_deref() == Some(name)
}

// Older drivers ask only for a link plan. Obtain the same proof explicitly
// when publishing a workspace receipt, never assume that the paths agree.
pub(in crate::forge_blood) fn confirm(
    dir: &Path,
    clang: &Path,
    program: &Path,
    name: &str,
) -> Option<()> {
    let path = dir.join(name);
    if !absent(&path) {
        return verified(&fs::read(path).ok()?, clang).then_some(());
    }
    let result = output(
        Command::new(clang)
            .arg(format!("--target={TARGET}"))
            .arg(format!(
                "-print-prog-name={}",
                program.file_name()?.to_str()?
            ))
            .arg("-v"),
    )
    .ok()?;
    accepted(clang, program, name, &result).then_some(())
}

pub(super) fn invoke(
    dir: &Path,
    clang: &Path,
    program: &Path,
    args: &[String],
    name: &str,
) -> io::Result<i32> {
    let path = dir.join(name);
    let expected = format!("{}\n", program.display());
    if let Ok(verbose) = fs::read(&path)
        && verified(&verbose, clang)
    {
        io::stdout().write_all(expected.as_bytes())?;
        io::stderr().write_all(&verbose)?;
        return Ok(0);
    }
    let result = output(Command::new(clang).args(args))?;
    if accepted(clang, program, name, &result) {
        let _ = write_object(&path, &result.stderr);
    }
    io::stdout().write_all(&result.stdout)?;
    io::stderr().write_all(&result.stderr)?;
    Ok(exit_code(result.status))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shadowed_programs_and_relative_search_paths_are_ambiguous() {
        let temp = crate::private_tmp::PrivateDir::new("program").unwrap();
        let dir = temp.path();
        let driver = dir.join("clang-23");
        let program = dir.join("ld.lld-23");
        fs::write(&program, "linker").unwrap();
        assert!(unambiguous(&driver, &program, dir.as_os_str()).is_some());
        assert!(unambiguous(&driver, &program, ".".as_ref()).is_none());
        let shadow = dir.join("other");
        fs::create_dir(&shadow).unwrap();
        fs::write(shadow.join("x86_64-unknown-linux-gnu-ld.lld-23"), "other").unwrap();
        assert!(unambiguous(&driver, &program, shadow.as_os_str()).is_none());
        fs::remove_file(shadow.join("x86_64-unknown-linux-gnu-ld.lld-23")).unwrap();
        fs::write(shadow.join("ld.lld-23"), "other").unwrap();
        assert!(unambiguous(&shadow.join("clang"), &program, dir.as_os_str()).is_none());
    }
    #[test]
    fn a_configuration_or_a_different_target_requires_clang() {
        let clang = std::env::current_exe().unwrap();
        let report = format!(
            "Target: {TARGET}\nInstalledDir: {}\n",
            clang.parent().unwrap().display()
        );
        assert!(verified(report.as_bytes(), &clang));
        assert!(!verified(
            format!("{report}Configuration file: foo.cfg\n").as_bytes(),
            &clang
        ));
        assert!(!verified(
            report.replace(TARGET, "other").as_bytes(),
            &clang
        ));
    }
}
