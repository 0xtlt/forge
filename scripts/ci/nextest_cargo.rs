//! Cargo entry point for nextest. Forge v0.2.0 cannot drive an external
//! subcommand with --llvm. Let nextest request metadata from Cargo and
//! route its actual test build through the released Forge.
use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn main() -> std::io::Result<ExitCode> {
    let mut args = env::args_os().skip(1).peekable();
    // CARGO_TERM_COLOR already controls Cargo's output.
    args.next_if(|arg| arg.to_string_lossy().starts_with("--color="));
    let mut command = if args.peek().is_some_and(|arg| arg == "test") {
        let home = PathBuf::from(env::var_os("CI_FORGE_HOME").unwrap());
        let mut forge = Command::new(home.join("bin").join(format!("forge{}", env::consts::EXE_SUFFIX)));
        forge
            .arg("--llvm")
            .args(args)
            .arg("--no-fail-fast")
            .env("FORGE_HOME", home)
            .env("FORGE_STORE", env::var_os("CI_FORGE_STORE").unwrap())
            .env("FORGE_SCHEDULER", "0");
        forge
    } else {
        let mut cargo = Command::new("cargo");
        cargo.args(args);
        cargo
    };
    let status = command.env_remove("CARGO").status()?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}
