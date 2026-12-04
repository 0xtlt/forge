//! `forge store verify`: audits a store and quarantines what fails.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// SHA-256 of `hello`.
const SHA: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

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

fn fixture() -> PathBuf {
    let home = std::env::temp_dir().join(format!("forge-store-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&home);
    let v1 = home.join("store/v1");
    let blob = v1.join("blobs").join(&SHA[..2]).join(SHA);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, b"hello").unwrap();
    let k1 = "a".repeat(64);
    let unit = v1.join("units/aa").join(&k1);
    fs::create_dir_all(&unit).unwrap();
    let manifest = format!(
        "forge-manifest\t1\ncrate\tx\ncreated\t0\nms\t1\nout\t{SHA}\t5\t0\tlibx.rlib\nstderr\t{SHA}\nstdout\t\nend\n"
    );
    fs::write(unit.join("b".repeat(64)), manifest).unwrap();
    home
}

#[test]
fn verify_reports_and_quarantines_tampered_entries() {
    let home = fixture();
    let blob = home.join("store/v1/blobs").join(&SHA[..2]).join(SHA);
    let out = forge(&home, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&out));

    // Same length, different bytes: only the digest can tell.
    fs::write(&blob, b"HELLO").unwrap();
    let out = forge(&home, &["verify", "--dry-run"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("does not match its SHA-256 (found)"), "{}", text(&out));
    assert!(blob.exists(), "a dry run changes nothing");

    let out = forge(&home, &["verify"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("2 quarantined"), "{}", text(&out));
    assert!(!blob.exists());
    assert_eq!(fs::read_dir(home.join("store/v1/quarantine")).unwrap().count(), 2);

    let out = forge(&home, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    let out = forge(&home, &["verify", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    let out = forge(&home, &["gc", "--all"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(!home.join("store/v1/quarantine").exists());
    fs::remove_dir_all(home).unwrap();
}
