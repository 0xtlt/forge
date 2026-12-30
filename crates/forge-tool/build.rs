//! Every `forge` process, each compiler wrapper included, used to load and
//! initialize the Security and CoreFoundation frameworks at startup, with
//! some 400 initializers in the libraries behind them. Only a TLS connection
//! calls into them. Ask dyld to initialize both on first use. An older dyld
//! ignores the request, and an older linker keeps the ordinary behavior.

use std::path::Path;
use std::process::{Command, Stdio};

const FLAGS: [&str; 2] = [
    "-Wl,-delay_framework,Security",
    "-Wl,-delay_framework,CoreFoundation",
];

fn supported(dir: &Path) -> bool {
    let source = dir.join("probe.c");
    std::fs::write(&source, "int main(void) { return 0; }\n").is_ok()
        && Command::new("cc")
            .args(FLAGS)
            .arg("-o")
            .arg(dir.join("probe"))
            .arg(&source)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
}

// A bundled library is a path dependency of the user's project. Resolve
// the two inherited package fields here, before it leaves this workspace.
fn standalone_manifests(root: &str, manifest: &str, out: &Path) {
    println!("cargo::rerun-if-changed=bundle/crates");
    for entry in std::fs::read_dir("bundle/crates").unwrap() {
        let entry = entry.unwrap();
        if !entry.path().join("Cargo.toml.in").is_file() {
            continue;
        }
        let name = entry.file_name();
        let path = Path::new(root).join("crates").join(&name).join(manifest);
        println!("cargo::rerun-if-changed={}", path.display());
        let text = std::fs::read_to_string(path)
            .unwrap()
            .replace(
                "version.workspace = true",
                concat!("version = \"", env!("CARGO_PKG_VERSION"), "\""),
            )
            .replace(
                "license.workspace = true",
                concat!("license = \"", env!("CARGO_PKG_LICENSE"), "\""),
            );
        std::fs::write(out.join(name).with_extension("toml"), text).unwrap();
    }
}

fn main() {
    // Cargo expands the bundle links when packaging. Use the original
    // files in checkouts, including Git installations without symlinks.
    // The .in suffix keeps Cargo from treating each input as a subpackage.
    let (root, manifest) = if Path::new("Cargo.toml.orig").is_file() {
        ("bundle", "Cargo.toml.in")
    } else {
        ("../..", "Cargo.toml")
    };
    println!("cargo::rustc-env=FORGE_SOURCE_ROOT={root}");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo::rerun-if-env-changed=SDKROOT");
    let target = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out = std::env::var_os("OUT_DIR").unwrap_or_default();
    standalone_manifests(root, manifest, Path::new(&out));
    // A custom linker need not be the one behind `cc`.
    let custom = std::env::var_os("RUSTC_LINKER").is_some();
    if target == "macos" && cfg!(target_os = "macos") && !custom && supported(Path::new(&out)) {
        for flag in FLAGS {
            println!("cargo::rustc-link-arg-bin=forge={flag}");
        }
    }
}
