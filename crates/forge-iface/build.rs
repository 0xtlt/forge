use std::path::Path;

fn main() {
    // Cargo expands the header link into a regular file. In a checkout
    // use the original even when Git is configured without symlinks.
    let header = if Path::new("Cargo.toml.orig").is_file() {
        let sdk = std::fs::read_to_string("forge_alloc.h").expect("missing allocator header");
        assert!(sdk.contains("#define FORGE_ALLOC_H"), "package from a checkout with symlinks enabled");
        "forge_alloc.h"
    } else {
        "../forge-allocator-abi/include/forge_alloc.h"
    };
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-env=FORGE_ALLOC_HEADER={header}");
}
