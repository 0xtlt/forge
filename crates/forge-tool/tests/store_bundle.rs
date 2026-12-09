//! `forge store export` / `forge store import`: a bundle moves units between
//! stores, the transport a distributed build uses between clients and workers.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// BLAKE3 of `hello`.
const DIGEST: &str = "ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f";

fn forge(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forge"))
        .arg("store")
        .args(args)
        .env("FORGE_HOME", home)
        .env("FORGE_STORE", home.join("store"))
        .env_remove("FORGE_STORE_VERIFY")
        .output()
        .unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn fixture(name: &str) -> PathBuf {
    let home = std::env::temp_dir().join(format!("forge-store-bundle-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&home);
    let v2 = home.join("store/v2");
    let blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"hello").unwrap();
    let k1 = "a".repeat(64);
    let unit = v2.join("units/aa").join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = format!(
        "forge-manifest\t2\ncrate\tx\ncreated\t0\nms\t1\nout\t{DIGEST}\t5\t0\tlibx.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"
    );
    fs::write(unit.join("b".repeat(64)), manifest).unwrap();
    home
}

#[test]
fn a_bundle_moves_a_unit_to_another_store() {
    let home = fixture("roundtrip");
    let bundle = home.join("bundle");
    let out = forge(&home, &["export", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("exported 1 units and 1 files"), "{}", text(&out));
    assert!(bundle.join("forge-store-bundle").is_file());

    let other = home.join("other-home");
    fs::create_dir_all(&other).unwrap();
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("imported 1 units and 1 files"), "{}", text(&out));
    let out = forge(&other, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&out));
    // Again: nothing left to do.
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("imported 0 units and 0 files"), "{}", text(&out));
    assert!(text(&out).contains("1 units and 1 files were already here"), "{}", text(&out));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn a_damaged_existing_blob_is_not_trusted() {
    let home = fixture("damaged-existing");
    let bundle = home.join("bundle");
    let out = forge(&home, &["export", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));

    // The destination has a regular file at the right blob path, but its
    // bytes are corrupt and there is no unit manifest yet.
    let other = home.join("other-home");
    let destination = other.join("store/v2/blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(destination.parent().unwrap()).unwrap();
    fs::write(&destination, b"HELLO").unwrap();
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let manifest = other.join("store/v2/units/aa").join("a".repeat(64)).join("b".repeat(64));
    assert!(!manifest.exists(), "a damaged destination published a unit");

    // The expected length is checked too.
    fs::write(&destination, b"HELLO!").unwrap();
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(!manifest.exists(), "a truncated destination published a unit");

    // A valid pre-existing blob still satisfies the import without being
    // ingested again.
    fs::write(&destination, b"hello").unwrap();
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("imported 1 units and 0 files"), "{}", text(&out));
    assert!(manifest.is_file());
    let out = forge(&other, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn a_damaged_bundle_is_refused() {
    let home = fixture("damaged");
    let bundle = home.join("bundle");
    let out = forge(&home, &["export", bundle.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let blob = bundle.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::write(&blob, b"HELLO").unwrap();

    let other = home.join("other-home");
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("cannot import"), "{}", text(&out));
    // Nothing of the unit was published.
    let out = forge(&other, &["status"]);
    assert!(text(&out).contains("compiled units   0"), "{}", text(&out));

    // A missing file, and a directory that is not a bundle.
    fs::remove_file(&blob).unwrap();
    let out = forge(&other, &["import", bundle.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let out = forge(&other, &["import", home.join("store").to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));

    // Usage.
    let out = forge(&other, &["import"]);
    assert_eq!(out.status.code(), Some(2));
    let out = forge(&other, &["export", "--bogus", "x"]);
    assert_eq!(out.status.code(), Some(2));
    fs::remove_dir_all(home).unwrap();
}
