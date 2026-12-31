//! `FORGE_EXPERIMENTAL_CARGO_SHIM=1`: Forge started as `cargo` stands in for
//! Cargo, and what runs `cargo` (a script, an editor, a Makefile) builds with
//! Forge. A link named `cargo` to `forge`, ahead of Cargo's on `PATH`, is all
//! there is to install (docs/cli.md). Without the variable the name means
//! nothing: the link is one more `forge`, and nothing here counts or changes
//! the environment.
//!
//! The shim has Cargo's commands and none of Forge's own: `cargo size` is the
//! plugin `cargo-size`, and `cargo --version` is what Cargo prints.
//!
//! What Forge runs as Cargo must not be Forge again:
//!
//! * A `cargo` that is this program is passed over wherever its name comes
//!   from: `PATH`, `CARGO`, `FORGE_CARGO` or `$CARGO_HOME/bin`. With no other,
//!   that is the error (`front::real_cargo`).
//! * Another tool's shim can run the next `cargo` on `PATH`, which is Forge.
//!   It has to print its version first, and Forge does not start under that
//!   question ([`never_nested`]).
//! * Whatever is left ends: the calls below each other are counted, up to
//!   [`MOST_NESTED`].

use std::ffi::{OsStr, OsString};
use std::path::Path;
use std::process::Command;

/// `1` turns the shim on.
pub(crate) const ENABLE_ENV: &str = "FORGE_EXPERIMENTAL_CARGO_SHIM";

/// How many calls of Forge as `cargo` this process is below.
pub(crate) const DEPTH_ENV: &str = "__FORGE_CARGO_SHIM_DEPTH";

/// Build scripts, tests and plugins run Cargo below Cargo, but only a few
/// deep. rustup's proxies stop at 20 too.
const MOST_NESTED: u32 = 20;

/// What to do when Forge finds no Cargo but itself.
pub(crate) const NAME_CARGO: &str = "Set FORGE_CARGO to the path of Cargo itself (`rustup which cargo` prints it)";

pub(crate) fn enabled() -> bool {
    std::env::var_os(ENABLE_ENV).is_some_and(|value| value == "1")
}

/// Whether this process was started as `cargo`, with the shim on.
pub(crate) fn active() -> bool {
    enabled() && std::env::args_os().next().is_some_and(|argv0| is_cargo(&argv0))
}

/// With the shim on, Forge refuses to start below `cmd`, under any name.
pub(crate) fn never_nested(cmd: &mut Command) {
    if enabled() {
        cmd.env(DEPTH_ENV, MOST_NESTED.to_string());
    }
}

fn is_cargo(argv0: &OsStr) -> bool {
    is_cargo_on(std::env::consts::OS, argv0)
}

/// Whether `argv0` is the name `cargo` on the system `os`. On Windows and
/// macOS file names ignore case: `CARGO` starts the same link there.
fn is_cargo_on(os: &str, argv0: &OsStr) -> bool {
    let Some(name) = Path::new(argv0).file_name() else { return false };
    match os {
        "windows" => name.eq_ignore_ascii_case("cargo") || name.eq_ignore_ascii_case("cargo.exe"),
        "macos" => name.eq_ignore_ascii_case("cargo"),
        _ => name == "cargo",
    }
}

/// Runs the command line as Cargo's, when this process was started as `cargo`
/// and the shim is on. None: this is `forge`, or a build runs it in front of
/// a compiler.
pub(crate) fn stand_in(argv0: &OsStr) -> Option<i32> {
    if !enabled() {
        return None;
    }
    let depth = std::env::var(DEPTH_ENV).ok().and_then(|depth| depth.parse().ok()).unwrap_or(0);
    if depth < MOST_NESTED && !is_cargo(argv0) {
        return None;
    }
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let in_build = std::env::var_os("__FORGE_WRAPPER").is_some();
    if in_build && (wraps_compiler(&args) || wraps_rustdoc(argv0, &args)) {
        return None;
    }
    if depth >= MOST_NESTED {
        eprintln!(
            "forge: error: the `cargo` that Forge runs starts Forge again ({depth} calls deep). {NAME_CARGO}"
        );
        return Some(101);
    }
    // SAFETY: nothing else runs in this process yet.
    unsafe { std::env::set_var(DEPTH_ENV, (depth + 1).to_string()) };
    let argv = args.iter().map(|arg| arg.to_str().map(str::to_owned)).collect::<Option<Vec<String>>>();
    Some(match argv {
        Some(argv) if !in_build => crate::cargo_command(&argv),
        // What a Forge build runs (a build script, a test) gets Cargo, as from
        // the toolchain ahead on its `PATH`: that build's wrapper is already in
        // the environment. And Forge only reads UTF-8 arguments.
        _ => crate::front::plain_cargo(&args),
    })
}

/// Whether Cargo started this process as its `RUSTC_WRAPPER`. That is Forge's
/// own path, which can end in `cargo` too. The compiler comes first, as `RUSTC`
/// names it: a mere `rustc` there is the command of `cargo rustc`.
fn wraps_compiler(args: &[OsString]) -> bool {
    let command = args.first().is_some_and(|arg| arg == "rustc") && std::env::var_os("RUSTC").is_none_or(|rustc| rustc != "rustc");
    let argv: Vec<String> = args.iter().map(|arg| arg.to_string_lossy().into_owned()).collect();
    !command && crate::wrapped_invocation(&argv)
}

/// Whether Cargo started this process as its `RUSTDOC`, by the path it has
/// there. The arguments do not tell: `cargo --version` starts with an option
/// as well.
fn wraps_rustdoc(argv0: &OsStr, args: &[OsString]) -> bool {
    std::env::var_os("__FORGE_RUSTDOC").is_some()
        && std::env::var_os("RUSTDOC").is_some_and(|rustdoc| rustdoc == argv0)
        && args.first().is_some_and(|arg| crate::starts_rustdoc(arg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_name_cargo_is_the_shim() {
        for name in ["cargo", "/home/u/.forge/shims/cargo", "./cargo"] {
            assert!(is_cargo(name.as_ref()), "{name}");
        }
        for name in ["forge", "/home/cargo/bin/forge", "cargo-size", "cargo.sh", "cargo2", "", "/"] {
            assert!(!is_cargo(name.as_ref()), "{name}");
        }
    }

    #[test]
    fn the_case_of_the_name_counts_only_where_files_have_one() {
        let systems = |name: &str| ["linux", "macos", "windows"].map(|os| is_cargo_on(os, name.as_ref()));
        for name in ["cargo", "./cargo"] {
            assert_eq!(systems(name), [true, true, true], "{name}");
        }
        for name in ["Cargo", "CARGO", "/usr/local/bin/cArGo"] {
            assert_eq!(systems(name), [false, true, true], "{name}");
        }
        for name in ["cargo.exe", "CARGO.EXE"] {
            assert_eq!(systems(name), [false, false, true], "{name}");
        }
        for name in ["CARGO-SIZE", "Cargo2", "cargo.exe.bak", "FORGE"] {
            assert_eq!(systems(name), [false, false, false], "{name}");
        }
        assert_eq!(is_cargo("CARGO".as_ref()), cfg!(any(windows, target_os = "macos")));
        assert_eq!(is_cargo("cargo.exe".as_ref()), cfg!(windows));
    }

    #[test]
    fn the_shim_is_in_no_key_and_no_compiler_sees_it() {
        for name in [ENABLE_ENV, DEPTH_ENV] {
            assert!(crate::wrapper::FRONT_END_ONLY_ENV.contains(&name), "{name}");
            assert!(!crate::wrapper::tracks_env(name) && !crate::wrapper::keys_env(name), "{name}");
        }
    }
}
