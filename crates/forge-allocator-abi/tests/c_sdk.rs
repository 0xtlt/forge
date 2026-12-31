//! Link standalone C and Zig clients against the allocator SDK.
#![cfg(any(unix, all(windows, target_env = "gnu")))]

use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::process::Command;

fn run(command: &mut Command) -> String {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(
        output.status.success(),
        "{command:?}\n{}",
        text(&output.stderr)
    );
    text(&output.stdout)
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let dest = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn sdk_command(program: impl AsRef<OsStr>, target: &Path) -> Command {
    // Cargo resolves every workspace member, even for a single offline build.
    // Give each client just the allocator crates and an empty Cargo home.
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = target.join("workspace");
    if workspace.exists() {
        fs::remove_dir_all(&workspace).unwrap();
    }
    let cargo_home = workspace.join("cargo-home");
    fs::create_dir_all(&cargo_home).unwrap();
    fs::write(
        workspace.join("Cargo.toml"),
        "[workspace]\nresolver = '2'\nmembers = ['forge-allocator-*']\n",
    )
    .unwrap();

    for name in [
        "forge-allocator-abi",
        "forge-allocator-core",
        "forge-allocator-os",
    ] {
        let src = package.parent().unwrap().join(name);
        let dst = workspace.join(name);
        copy_dir(&src.join("src"), &dst.join("src"));
        fs::copy(src.join("Cargo.toml"), dst.join("Cargo.toml")).unwrap();
    }
    let abi = workspace.join("forge-allocator-abi");
    // Cargo validates the explicit benchmark target even with --lib.
    copy_dir(&package.join("benches"), &abi.join("benches"));
    fs::copy(package.join("zig-sdk.sh"), abi.join("zig-sdk.sh")).unwrap();

    let mut command = Command::new(program);
    command
        .current_dir(abi)
        .env("CARGO_HOME", cargo_home)
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_TARGET_DIR", target);
    command
}

#[test]
fn a_c_program_uses_the_static_library() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("c-sdk");
    let cargo = std::env::var_os("CARGO").unwrap_or("cargo".into());
    run(sdk_command(cargo, &work)
        .args([
            "rustc",
            "--lib",
            "--crate-type",
            "staticlib",
            "--features",
            if cfg!(feature = "hardened") {
                "staticlib,hardened"
            } else {
                "staticlib"
            },
        ])
        .args(["--release", "--offline"])
        // The archive has no unwinder, and only what the entry points need.
        .args(["--config", "profile.release.panic='abort'"])
        .args(["--config", "profile.release.lto='fat'"])
        .args(["--config", "profile.release.codegen-units=1"]));
    let archive = work.join("release/libforge_allocator_abi.a");

    let default_cc = if cfg!(windows) { "gcc" } else { "cc" };
    let compiler = std::env::var_os("CC").unwrap_or_else(|| default_cc.into());
    let program = work.join(format!("sdk{}", std::env::consts::EXE_SUFFIX));
    run(Command::new(&compiler)
        .args([
            "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread", "-I",
        ])
        .arg(package.join("include"))
        .arg(package.join("tests/c/sdk.c"))
        .arg(&archive)
        .arg("-o")
        .arg(&program));
    assert_eq!(
        run(&mut Command::new(&program)).replace("\r\n", "\n"),
        "ok\n"
    );
    // Keep the Unix fast-profile code size check. MinGW and hardened
    // builds retain cold bounds checks that call the aborting panic handler.
    #[cfg(all(unix, not(feature = "hardened")))]
    {
        let bytes = fs::read(&program).unwrap();
        assert!(!bytes.windows(9).any(|name| name == b"panicking"));
    }

    // The header is C++ too. Some systems have a C compiler alone.
    let cxx = if cfg!(windows) { "g++" } else { "c++" };
    if Command::new(cxx).arg("--version").output().is_err() {
        eprintln!("no c++ command: the header was not checked as C++");
        return;
    }
    run(Command::new(cxx)
        .args(["-fsyntax-only", "-Wall", "-Wextra", "-Werror"])
        .args(["-x", "c++", "-include"])
        .arg(package.join("include/forge_alloc.h"))
        .arg("-"));
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn zig_links_the_standalone_archive_with_libc() {
    let zig = std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into());
    let Ok(version) = Command::new(&zig).arg("version").output() else {
        return;
    };
    if !version.stdout.starts_with(b"0.16.") && !version.stdout.starts_with(b"0.17.") {
        return;
    }
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("zig-sdk");
    let profile = if cfg!(feature = "hardened") {
        "hardened"
    } else {
        "standard"
    };
    run(sdk_command("sh", &target).args(["zig-sdk.sh", profile]));
    let dir = target.join("release");
    for file in ["include/forge_alloc.zig", "tests/sdk.zig"] {
        let source = package.join(file);
        fs::copy(&source, dir.join(source.file_name().unwrap())).unwrap();
    }
    run(Command::new(zig).current_dir(&dir).args([
        "build-exe",
        "sdk.zig",
        "libforge_alloc.a",
        "-lc",
    ]));
    assert_eq!(
        run(&mut Command::new(dir.join("sdk"))).trim(),
        forge_allocator_abi::LAYOUT_ID.to_string()
    );
}
