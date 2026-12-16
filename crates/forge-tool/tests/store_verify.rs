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

#[test]
fn verify_missing_optional_incremental_blob_quarantines_only_incr_record() {
    let home = fixture_named("missing-incr-blob");
    let k1 = "a".repeat(64);
    let k2 = "b".repeat(64);
    let missing_sha = "9".repeat(64);
    let incr_record = home.join("store/v2/incr/aa").join(&k1).join(&k2);
    fs::create_dir_all(incr_record.parent().unwrap()).unwrap();
    fs::write(
        &incr_record,
        format!(
            "forge-incr\t1\ncrate-dir\tx-1abc\nsession-dir\ts-1000-2000-abcdef\nfile\t{missing_sha}\t42\tdep-graph.bin\nend\n"
        ),
    )
    .unwrap();
    let unit_manifest = home.join("store/v2/units/aa").join(&k1).join(&k2);
    assert!(unit_manifest.is_file());

    // Dry-run reports the broken incremental record without modifying anything.
    let dry = forge(&home, &["verify", "--dry-run"]);
    assert_eq!(dry.status.code(), Some(1), "{}", text(&dry));
    assert!(text(&dry).contains("incremental file dep-graph.bin is missing or damaged (found)"), "{}", text(&dry));
    assert!(text(&dry).contains("1 units verified, 0 damaged"), "{}", text(&dry));
    assert!(incr_record.is_file() && unit_manifest.is_file());

    // Live verify quarantines ONLY the `v2/incr/` record and keeps `v2/units/` intact!
    let fix = forge(&home, &["verify"]);
    assert_eq!(fix.status.code(), Some(1), "{}", text(&fix));
    assert!(text(&fix).contains("1 units verified, 0 damaged"), "{}", text(&fix));
    assert!(text(&fix).contains("1 quarantined"), "{}", text(&fix));
    assert!(!incr_record.exists(), "broken v2/incr record must be quarantined");
    assert!(unit_manifest.is_file(), "parent compiled unit in v2/units/ must remain intact");

    // Re-verifying is now clean with the compiled unit still valid.
    let clean = forge(&home, &["verify"]);
    assert!(clean.status.success(), "{}", text(&clean));
    assert!(text(&clean).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&clean));
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn status_and_path_reject_extra_arguments() {
    let home = fixture_named("extra-args");
    for cmd in ["status", "path"] {
        let out = forge(&home, &[cmd]);
        assert_eq!(out.status.code(), Some(0), "{}", text(&out));
        let out = forge(&home, &[cmd, "--bogus"]);
        assert_eq!(out.status.code(), Some(2), "{}", text(&out));
        assert!(text(&out).contains(&format!("usage: forge store {cmd}")), "{}", text(&out));
        assert!(out.stdout.is_empty(), "{}", text(&out));
    }
    fs::remove_dir_all(home).unwrap();
}

#[test]
fn cli_gc_status_and_verify_handle_compressed_cold_blobs() {
    use std::time::{Duration, SystemTime};

    /// BLAKE3 of 65,536 zero bytes.
    const ZERO_64K_DIGEST: &str = "3bdeaf8f8e98780b318106aafdc3ca257f73df123d97b69112b26044c91a7d56";

    let home = std::env::temp_dir().join(format!("forge-store-verify-{}-cold-zst", std::process::id()));
    let _ = fs::remove_dir_all(&home);
    let v2 = home.join("store/v2");

    let blob = v2.join("blobs").join(&ZERO_64K_DIGEST[..2]).join(ZERO_64K_DIGEST);
    fs::create_dir_all(blob.parent().unwrap()).unwrap();
    fs::write(&blob, vec![0u8; 65536]).unwrap();
    let stderr_blob = v2.join("blobs").join(&DIGEST[..2]).join(DIGEST);
    fs::create_dir_all(stderr_blob.parent().unwrap()).unwrap();
    fs::write(&stderr_blob, b"hello").unwrap();

    let k1 = "1".repeat(64);
    let k2 = "2".repeat(64);
    let unit_dir = v2.join("units/11").join(&k1);
    fs::create_dir_all(&unit_dir).unwrap();
    let manifest_path = unit_dir.join(&k2);
    let manifest = format!(
        "forge-manifest\t2\ncrate\tx\ncreated\t0\nms\t1\nout\t{ZERO_64K_DIGEST}\t65536\t0\tlibx.rlib\nstderr\t{DIGEST}\nstdout\t\nend\n"
    );
    fs::write(&manifest_path, manifest).unwrap();

    // Age manifest and blob past 24h cold threshold (within 30-day gc window).
    let cold = SystemTime::now() - Duration::from_secs(48 * 3600);
    fs::File::options().write(true).open(&blob).unwrap().set_modified(cold).unwrap();
    fs::File::options().write(true).open(&manifest_path).unwrap().set_modified(cold).unwrap();

    let pre = forge(&home, &["verify"]);
    assert!(pre.status.success(), "pre-gc verify failed: {}", text(&pre));

    let gc = forge(&home, &["gc"]);
    assert!(gc.status.success(), "gc failed: {}", text(&gc));
    assert!(text(&gc).contains("compressed 1 cold files"), "{}", text(&gc));
    let zst = v2.join("blobs").join(&ZERO_64K_DIGEST[..2]).join(format!("{ZERO_64K_DIGEST}.zst"));
    assert!(!blob.exists() && zst.is_file());

    let st = forge(&home, &["status"]);
    assert!(st.status.success(), "status failed: {}", text(&st));
    assert!(text(&st).contains("1 compressed"), "{}", text(&st));

    let ok = forge(&home, &["verify"]);
    assert!(ok.status.success(), "verify after gc failed: {}", text(&ok));
    assert!(text(&ok).contains("2 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&ok));

    // Corrupting `.zst` is detected and quarantined along with its unit manifest.
    let mut corrupt = fs::read(&zst).unwrap();
    corrupt[0] ^= 0xff;
    fs::write(&zst, &corrupt).unwrap();
    let bad = forge(&home, &["verify"]);
    assert_eq!(bad.status.code(), Some(1), "{}", text(&bad));
    assert!(!zst.exists(), "corrupt .zst must be quarantined");
    assert!(text(&bad).contains("2 quarantined"), "{}", text(&bad));

    fs::remove_dir_all(home).unwrap();
}

#[test]
fn verify_corrupt_incremental_pack_quarantines_only_incr_pack_and_record() {
    let home = fixture_named("corrupt-incr-pack");
    let k1 = "a".repeat(64);
    let k2 = "b".repeat(64);
    let pack_sha = "7".repeat(64);
    let pack_path = home.join("store/v2/incr-packs/77").join(format!("{pack_sha}.zst"));
    fs::create_dir_all(pack_path.parent().unwrap()).unwrap();
    let corrupt_bytes = b"corrupted-zstd-incremental-pack-payload";
    fs::write(&pack_path, corrupt_bytes).unwrap();

    let incr_record = home.join("store/v2/incr/aa").join(&k1).join(&k2);
    fs::create_dir_all(incr_record.parent().unwrap()).unwrap();
    fs::write(
        &incr_record,
        format!(
            "forge-incr\t2\ncrate-dir\tx-1abc\nsession-dir\ts-1000-2000-abcdef\npack\t{pack_sha}\t{}\t128\t2\nend\n",
            corrupt_bytes.len()
        ),
    )
    .unwrap();
    let unit_manifest = home.join("store/v2/units/aa").join(&k1).join(&k2);
    assert!(unit_manifest.is_file());

    // Dry-run flags both corrupt pack and referencing record without modifying anything.
    let dry = forge(&home, &["verify", "--dry-run"]);
    assert_eq!(dry.status.code(), Some(1), "{}", text(&dry));
    assert!(text(&dry).contains("incremental pack is corrupt"), "{}", text(&dry));
    assert!(text(&dry).contains("1 units verified, 0 damaged"), "{}", text(&dry));
    assert!(pack_path.is_file() && incr_record.is_file() && unit_manifest.is_file());

    // Live verify quarantines BOTH the corrupt `.zst` pack and `v2/incr/` record,
    // leaving the compiled unit in `v2/units/` and its blob in `v2/blobs/` intact.
    let fix = forge(&home, &["verify"]);
    assert_eq!(fix.status.code(), Some(1), "{}", text(&fix));
    assert!(text(&fix).contains("1 units verified, 0 damaged"), "{}", text(&fix));
    assert!(text(&fix).contains("2 quarantined"), "{}", text(&fix));
    assert!(!pack_path.exists(), "corrupt v2/incr-packs pack must be quarantined");
    assert!(!incr_record.exists(), "referencing v2/incr record must be quarantined");
    assert!(unit_manifest.is_file(), "parent compiled unit must remain intact");

    // Re-verifying is now clean.
    let clean = forge(&home, &["verify"]);
    assert!(clean.status.success(), "{}", text(&clean));
    assert!(text(&clean).contains("1 files verified, 0 damaged; 1 units verified, 0 damaged"), "{}", text(&clean));
    fs::remove_dir_all(home).unwrap();
}
