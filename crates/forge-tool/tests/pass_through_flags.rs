//! Cargo's own commands that `forge` passes through get no `forge` flags
//! (cargo rejects them); other subcommands get every argument as given.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-pass-through-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // A cargo that prints its arguments, one per line.
        let cargo = dir.join("cargo");
        fs::write(&cargo, "#!/bin/sh\nfor a in \"$@\"; do echo \"$a\"; done\n").unwrap();
        fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
        Fixture(dir)
    }

    /// The arguments the stand-in cargo got for `forge args`.
    fn cargo_args(&self, args: &[&str]) -> Vec<String> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_forge"));
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO_ALIAS_"].iter().any(|p| name.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        let out = cmd
            .args(args)
            .current_dir(&self.0)
            .env("FORGE_CARGO", self.0.join("cargo"))
            .env("FORGE_HOME", self.0.join("home"))
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().lines().map(str::to_owned).collect()
    }
}

#[test]
fn builtin_commands_get_no_forge_flags() {
    let f = Fixture::new("builtin");
    assert_eq!(f.cargo_args(&["--llvm", "clean", "-q", "-p", "a"]), ["clean", "-q", "-p", "a"]);
    assert_eq!(f.cargo_args(&["--power", "eco", "--no-store", "tree", "-q", "--llvm"]), ["tree", "-q"]);
    assert_eq!(f.cargo_args(&["--power=eco", "-q", "uninstall", "x", "--", "--llvm"]), ["-q", "uninstall", "x", "--", "--llvm"]);
}

#[test]
fn other_subcommands_get_every_argument() {
    let f = Fixture::new("third-party");
    assert_eq!(f.cargo_args(&["-q", "frobnicate", "--llvm", "--power", "eco"]), ["-q", "frobnicate", "--llvm", "--power", "eco"]);
}
