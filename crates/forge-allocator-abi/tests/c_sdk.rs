//! Link standalone C and Zig clients against the allocator SDK.
#![cfg(any(unix, all(windows, target_env = "gnu")))]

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

#[test]
fn a_c_program_uses_the_static_library() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("c-sdk");
    let cargo = std::env::var_os("CARGO").unwrap_or("cargo".into());
    run(Command::new(cargo)
        .current_dir(package)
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
        .args(["--release", "--locked", "--offline"])
        // The archive has no unwinder, and only what the entry points need.
        .args(["--config", "profile.release.panic='abort'"])
        .args(["--config", "profile.release.lto='fat'"])
        .args(["--config", "profile.release.codegen-units=1"])
        .arg("--target-dir")
        .arg(&work));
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
    assert_eq!(run(&mut Command::new(&program)).replace("\r\n", "\n"), "ok\n");
    // Keep the Unix fast-profile code size check. MinGW and hardened
    // builds retain cold bounds checks that call the aborting panic handler.
    #[cfg(all(unix, not(feature = "hardened")))]
    {
        let bytes = std::fs::read(&program).unwrap();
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
    run(Command::new("sh")
        .current_dir(package)
        .env("CARGO_TARGET_DIR", &target)
        .env("CARGO_NET_OFFLINE", "true")
        .arg("zig-sdk.sh")
        .arg(profile));
    let dir = target.join("release");
    for file in ["include/forge_alloc.zig", "tests/sdk.zig"] {
        let source = package.join(file);
        std::fs::copy(&source, dir.join(source.file_name().unwrap())).unwrap();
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
