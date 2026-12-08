//! `forge store verify`: audits a store and quarantines what fails.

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

fn fixture() -> PathBuf {
    fixture_named("tampered")
}

fn fixture_named(name: &str) -> PathBuf {
    let home = std::env::temp_dir().join(format!("forge-store-verify-{}-{name}", std::process::id()));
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
fn verify_reports_and_quarantines_tampered_entries() {
    let home = fixture();
    let blob = home.join("store/v2/blobs").join(&DIGEST[..2]).join(DIGEST);
    let out = forge(&home, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&out));

    // Same length, different bytes: only the digest can tell.
    fs::write(&blob, b"HELLO").unwrap();
    let out = forge(&home, &["verify", "--dry-run"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("does not match its BLAKE3 digest (found)"), "{}", text(&out));
    assert!(blob.exists(), "a dry run changes nothing");

    let out = forge(&home, &["verify"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("2 quarantined"), "{}", text(&out));
    assert!(text(&out).contains("2 problem(s) found: 2 moved to the quarantine;"), "{}", text(&out));
    assert!(!blob.exists());
    assert_eq!(fs::read_dir(home.join("store/v2/quarantine")).unwrap().count(), 2);

    let out = forge(&home, &["verify"]);
    assert!(out.status.success(), "{}", text(&out));
    let out = forge(&home, &["verify", "--bogus"]);
    assert_eq!(out.status.code(), Some(2));
    let out = forge(&home, &["gc", "--all"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(!home.join("store/v2/quarantine").exists());
    fs::remove_dir_all(home).unwrap();
}

/// A shard verify cannot list is reported and fails the audit; it is not
/// counted as moved.
#[cfg(unix)]
#[test]
fn verify_fails_on_a_shard_it_cannot_read() {
    use std::os::unix::fs::PermissionsExt;
    let home = fixture_named("unreadable");
    let shard = home.join("store/v2/blobs").join(&DIGEST[..2]);
    fs::set_permissions(&shard, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read_dir(&shard).is_ok() {
        // Root reads it anyway.
        fs::set_permissions(&shard, fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_dir_all(home).unwrap();
        return;
    }
    let out = forge(&home, &["verify", "--dry-run"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("cannot be read"), "{}", text(&out));
    let out = forge(&home, &["verify"]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    assert!(text(&out).contains("1 left in place"), "{}", text(&out));
    fs::set_permissions(&shard, fs::Permissions::from_mode(0o755)).unwrap();
    fs::remove_dir_all(home).unwrap();
}
