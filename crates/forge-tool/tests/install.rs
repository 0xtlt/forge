//! `forge install --path`: workspace root package, package Cargo config, and inline `install.root`.

mod common;

use common::{Sandbox, stderr, stdout};
use std::process::Command;

#[test]
fn path_install_root_member_package_config_and_inline_install_root() {
    let exe_name = format!("app{}", std::env::consts::EXE_SUFFIX);

    // 1. At a workspace root whose default-members only names a child, installs the root package.
    let sb = Sandbox::new("install-ws");
    sb.write_files(
        "ws",
        &[
            ("Cargo.toml", "[package]\nname='app'\nversion='0.1.0'\nedition='2021'\n[dependencies]\nold={package='app',path='old'}\n[workspace]\nmembers=['child']\ndefault-members=['child']\nexclude=['old']\n"),
            ("src/main.rs", "fn main() { println!(\"root\"); }"),
            ("child/Cargo.toml", "[package]\nname='child'\nversion='0.1.0'\nedition='2021'\n"),
            ("child/src/main.rs", "compile_error!(\"unexpected default member\");"),
            ("old/Cargo.toml", "[package]\nname='app'\nversion='0.0.1'\nedition='2021'\n"),
            ("old/src/lib.rs", ""),
        ],
    );
    let target = sb.join("target");
    let out = sb.run_forge(&sb.join("ws"), &["install", "--llvm", "--offline", "--path", ".", "--root", "installed"], &[("CARGO_TARGET_DIR", target.to_str().unwrap())]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&Command::new(sb.join("ws/installed/bin").join(&exe_name)).output().unwrap()).trim(), "root");

    // 2. Path installs read the package's `.cargo/config.toml`, not the caller's.
    sb.write_crate("project/app", "app", "src/main.rs", r#"fn main() { println!("{}", env!("FORGE_FIXTURE_ORIGIN")); }"#, "");
    sb.write("project/.cargo/config.toml", "[env]\nFORGE_FIXTURE_ORIGIN='package'\n");
    sb.write("caller/.cargo/config.toml", "[env]\nFORGE_FIXTURE_ORIGIN='caller'\n");
    let out = sb.run_forge(&sb.join("caller"), &["install", "--llvm", "--offline", "--path", "../project/app", "--root", "installed"], &[("CARGO_TARGET_DIR", target.to_str().unwrap())]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&Command::new(sb.join("caller/installed/bin").join(&exe_name)).output().unwrap()).trim(), "package");

    // 3. Inline `install = { root = 'installed' }` selects the install root instead of CARGO_HOME.
    let inline = sb.write_crate("inline", "app", "src/main.rs", "fn main() {}\n", "");
    sb.write("inline/.cargo/config.toml", "install = { root = 'installed' }\n");
    let cargo_home = sb.join("cargo-home");
    let out = sb.run_forge(&inline, &["install", "--llvm", "--offline", "--path", "."], &[("CARGO_HOME", cargo_home.to_str().unwrap()), ("CARGO_TARGET_DIR", target.to_str().unwrap())]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(inline.join("installed/bin").join(&exe_name).is_file() && inline.join("installed/.crates2.json").is_file() && !cargo_home.join(".crates2.json").exists());
}
