//! End-to-end regression test for automatic host-macro LLVM fallback in native
//! unwinding builds (`dev` profile), where Cargo shares unwinding library
//! crates between the host proc-macro graph and the target graph.
#![cfg(unix)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FORGE: &str = env!("CARGO_BIN_EXE_forge");

fn toolchain_rustc() -> PathBuf {
    if let Some(rustc) = option_env!("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    let sibling = Path::new(env!("CARGO")).parent().unwrap().join("rustc");
    if sibling.is_file() { sibling } else { PathBuf::from("rustc") }
}

#[test]
fn unwinding_dev_build_demotes_proc_macro_and_transitive_shared_libraries() {
    let dir = std::env::temp_dir().join(format!("forge-host-macro-fallback-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");

    let write_pkg = |name: &str, toml_extra: &str, src: &str| {
        let root = ws.join(name);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{toml_extra}"),
        )
        .unwrap();
        fs::write(root.join("src/lib.rs"), src).unwrap();
    };

    write_pkg("leaf", "", "pub fn answer() -> u32 { 42 }\n");
    write_pkg("mid", "\n[dependencies]\nleaf = { path = \"../leaf\" }\n", "pub fn value() -> u32 { leaf::answer() }\n");
    write_pkg(
        "mac",
        "\n[lib]\nproc-macro = true\n\n[dependencies]\nmid = { path = \"../mid\" }\n",
        "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn gen(_: TokenStream) -> TokenStream {\n    format!(\"pub const N: u32 = {};\", mid::value()).parse().unwrap()\n}\n",
    );
    write_pkg(
        "app",
        "\n[dependencies]\nmac = { path = \"../mac\" }\nmid = { path = \"../mid\" }\n",
        "mac::gen!();\npub fn check() -> u32 { N + mid::value() }\n",
    );
    // Default unwinding `dev` profile (no `panic = "abort"`): Cargo shares
    // `mid` and `leaf` between the proc-macro `mac` and the target crate `app`.
    fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"app\", \"mac\", \"mid\", \"leaf\"]\nresolver = \"2\"\n").unwrap();

    // Dummy backend file so the wrapper treats Forge as active; the shim below
    // strips `-Zcodegen-backend=...` before calling the real rustc, records
    // which backend each crate received, and simulates a SIGSEGV during macro
    // expansion of `app` whenever `leaf` was compiled by Forge.
    let fake_backend = dir.join(format!("librustc_codegen_forge.{}", std::env::consts::DLL_EXTENSION));
    fs::write(&fake_backend, b"fake-backend").unwrap();
    let calls = dir.join("calls");
    let leaf_backend = dir.join("leaf-backend");

    common::write_executable(
        &dir.join("bin/rustc"),
        &format!(
            "#!/bin/sh\n\
             crate=''\n\
             be=llvm\n\
             emit_link=0\n\
             prev=''\n\
             for a in \"$@\"; do\n\
                 case \"$prev\" in\n\
                     --crate-name) crate=\"$a\" ;;\n\
                     -Z) case \"$a\" in codegen-backend=*) be=forge ;; esac ;;\n\
                 esac\n\
                 case \"$a\" in\n\
                     --crate-name=*) crate=\"${{a#--crate-name=}}\" ;;\n\
                     -Zcodegen-backend=*) be=forge ;;\n\
                     --emit=*link*) emit_link=1 ;;\n\
                 esac\n\
                 prev=\"$a\"\n\
             done\n\
             if [ \"$be\" = forge ] && [ \"${{__FORGE_LLVM_CODEGEN:-0}}\" = 1 ]; then\n\
                 be=llvm\n\
             fi\n\
             if [ -n \"$crate\" ] && [ \"$emit_link\" = 1 ]; then\n\
                 echo \"$crate $be\" >> {calls:?}\n\
                 if [ \"$crate\" = leaf ]; then\n\
                     printf '%s' \"$be\" > {leaf_backend:?}\n\
                 fi\n\
                 if [ \"$crate\" = app ] && [ -f {leaf_backend:?} ] && [ \"$(cat {leaf_backend:?})\" = forge ]; then\n\
                     kill -11 $$\n\
                 fi\n\
             fi\n\
             n=$#\n\
             i=0\n\
             skip_next=0\n\
             while [ \"$i\" -lt \"$n\" ]; do\n\
                 a=\"$1\"\n\
                 shift\n\
                 i=$((i + 1))\n\
                 if [ \"$skip_next\" = 1 ]; then\n\
                     skip_next=0\n\
                     continue\n\
                 fi\n\
                 case \"$a\" in\n\
                     -Zcodegen-backend=*) continue ;;\n\
                     -Z)\n\
                         if [ \"$i\" -lt \"$n\" ]; then\n\
                             case \"$1\" in\n\
                                 codegen-backend=*) skip_next=1; continue ;;\n\
                             esac\n\
                         fi\n\
                         ;;\n\
                 esac\n\
                 set -- \"$@\" \"$a\"\n\
             done\n\
             exec {rustc:?} \"$@\"\n",
            calls = calls,
            leaf_backend = leaf_backend,
            rustc = toolchain_rustc(),
        ),
    );

    let mut cmd = Command::new(FORGE);
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let ours = ["CARGO", "RUST", "FORGE_", "__FORGE_"].iter().any(|p| name.starts_with(p));
        if ours && !matches!(name.as_str(), "CARGO_HOME" | "RUSTUP_HOME") {
            cmd.env_remove(name);
        }
    }
    let out = cmd
        .env_remove("CI")
        .args(["build", "-p", "app", "--no-store", "--offline"])
        .current_dir(&ws)
        .env("FORGE_BACKEND", &fake_backend)
        .env("FORGE_CARGO", env!("CARGO"))
        .env("FORGE_RUSTC", dir.join("bin/rustc"))
        .env("FORGE_HOME", dir.join("home"))
        .env("FORGE_STORE", dir.join("store"))
        .env("FORGE_NATIVE_CACHE", "0")
        .env("CARGO_NET_OFFLINE", "true")
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&out.stderr);
    let recorded = fs::read_to_string(&calls).unwrap_or_default();
    let _ = fs::remove_dir_all(&dir);

    assert!(out.status.success(), "expected fallback build to succeed:\nstderr:\n{stderr}\ncalls:\n{recorded}");
    assert!(
        stderr.contains("the proc-macro `mac`, compiled by the Forge backend") && stderr.contains("using LLVM for it and for the host libraries it links"),
        "expected host-macro fallback warning:\n{stderr}"
    );
    assert!(
        !stderr.contains("the Forge backend was not to blame"),
        "must not clear fallback when transitive host library was compiled by Forge:\n{stderr}"
    );
    assert!(
        !stderr.contains("the Forge backend cannot compile `app`"),
        "must not blame target crate `app`:\n{stderr}"
    );
    // Attempt 1 compiled leaf, mid, mac with Forge; retry compiled all three with LLVM.
    assert!(recorded.contains("leaf forge\n"), "calls:\n{recorded}");
    assert!(recorded.contains("mid forge\n"), "calls:\n{recorded}");
    assert!(recorded.contains("mac forge\n"), "calls:\n{recorded}");
    assert!(recorded.contains("leaf llvm\n"), "leaf must be rebuilt with LLVM:\n{recorded}");
    assert!(recorded.contains("mid llvm\n"), "mid must be rebuilt with LLVM:\n{recorded}");
    assert!(recorded.contains("mac llvm\n"), "mac must be rebuilt with LLVM:\n{recorded}");
}
