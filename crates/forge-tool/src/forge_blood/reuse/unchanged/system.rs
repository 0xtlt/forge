//! Track the host part of a workspace link. Ask LLD for the files it
//! actually read, including startup objects and libraries pulled in by
//! linker scripts. Watch both the actual files and higher priority
//! candidates. The saved paths are never used to construct a command.
use super::{FileIdentity, Hasher, regular};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

mod search;

const RECORD: &str = "host-inputs";
pub(in crate::forge_blood) const ENABLED: &str = "workspace";
pub(in crate::forge_blood) const DEPFILE: &str = "host.d";

// Never exempt an entire positional block from the host proof. Each
// object must be verified by the IR driver, or be a known standard input.
pub(in crate::forge_blood) fn covered(
    dir: &Path,
    dest: &str,
    files: &[String],
    verified: &BTreeSet<&str>,
) -> Option<()> {
    let archives: Vec<PathBuf> = serde_json::from_slice(&fs::read(dir.join(ENABLED)).ok()?).ok()?;
    for file in files {
        if verified.contains(file.as_str()) {
            continue;
        }
        let path = Path::new(file);
        // link_objects already checked the content-addressed name, archive
        // members and digest. Require that name in this exact std store.
        if file.ends_with(".a") && archives.iter().any(|a| a.file_name() == path.file_name()) {
            continue;
        }
        // Blood 0.0.25 and 0.0.26 emit elf_rosetta_data_anchor_bytes
        // directly, without a compiler job. Accept only the fixed ELF.
        if file.strip_suffix(".rosetta.o") == Some(dest)
            && regular(path)?.len() == 592
            && crate::hash::matches(
                &fs::read(path).ok()?,
                "beba37a7201ddb70ef41c7e165ebbc4a0067991e67cff6256e40c840887be090",
            )
        {
            continue;
        }
        return None;
    }
    Some(())
}

fn digest(
    paths: &BTreeSet<PathBuf>,
    missing: &BTreeSet<PathBuf>,
    before: SystemTime,
) -> Option<String> {
    if paths.is_empty() || paths.len() > 256 || missing.len() > 1024 {
        return None;
    }
    let mut h = Hasher::derive_key("forge blood host link v2");
    for path in paths {
        if !path.is_absolute() {
            return None;
        }
        let real = path.canonicalize().ok()?;
        let meta = fs::metadata(path).ok()?;
        let id = FileIdentity::from_metadata(&meta)?;
        if !id.settled(before) || !meta.is_dir() && !meta.is_file() {
            return None;
        }
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(real.as_os_str().as_encoded_bytes());
        h.field(id.stamp_string());
        h.field(meta.mode().to_le_bytes());
    }
    // Follow dangling links here. Their external target can appear
    // without changing a single directory in the linker's search list.
    h.field("negative lookups");
    for path in missing {
        if !path.is_absolute()
            || !matches!(fs::metadata(path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
        {
            return None;
        }
        h.field(path.as_os_str().as_encoded_bytes());
    }
    Some(h.hex())
}

pub(in crate::forge_blood) fn record(
    dir: &Path,
    before: SystemTime,
    dest: &str,
    flags: &[String],
    objects: &[String],
    replacements: &BTreeMap<String, String>,
) -> Option<()> {
    let path = dir.join(DEPFILE);
    if regular(&path)?.len() > 2 * 1024 * 1024 {
        return None;
    }
    let file = fs::read_to_string(path).ok()?;
    // Accept only LLD's simple one-input-per-line make rule. All the
    // independently checked application and standard inputs must appear.
    let (rule, _) = file.split_once("\n\n")?;
    let list = rule.strip_prefix(dest)?.strip_prefix(": \\\n ")?;
    let mut expected: BTreeSet<_> = objects
        .iter()
        .map(|p| replacements.get(p).unwrap_or(p).as_str())
        .collect();
    let mut paths = BTreeSet::new();
    for input in list.split(" \\\n ") {
        if input.contains(['\\', '$', '#', '\r', '\n', '\t', ' ']) {
            return None;
        }
        if !expected.remove(input) {
            paths.insert(PathBuf::from(input));
        }
    }
    if !expected.is_empty() || paths.is_empty() || paths.len() > 256 {
        return None;
    }
    let missing = search::resolve(flags, objects, &mut paths)?;
    let key = digest(&paths, &missing, before)?;
    let bytes = serde_json::to_vec(&(paths, missing, key)).ok()?;
    super::super::write(&dir.join(RECORD), &bytes).ok()
}

pub(super) fn save(dir: &Path, build: &Path) -> Option<()> {
    let data = fs::read(dir.join(RECORD)).ok()?;
    super::super::write(&build.join(RECORD), &data).ok()
}

pub(super) fn check(build: &Path) -> Option<String> {
    let file = build.join(RECORD);
    if regular(&file)?.len() > 1024 * 1024 {
        return None;
    }
    let (paths, missing, key): (BTreeSet<PathBuf>, BTreeSet<PathBuf>, String) =
        serde_json::from_slice(&fs::read(file).ok()?).ok()?;
    (digest(&paths, &missing, SystemTime::now())? == key).then_some(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_positional_object_is_not_proof_of_origin() {
        let temp = crate::private_tmp::PrivateDir::new("origins").unwrap();
        let dir = temp.path();
        fs::write(dir.join(ENABLED), r#"["std/libblood_std-ok.a"]"#).unwrap();
        let verified = BTreeSet::from(["app.o", "runtime.o"]);
        let mut files = vec![
            "app.o".into(),
            "runtime.o".into(),
            "staged/libblood_std-ok.a".into(),
        ];
        assert!(covered(dir, "app", &files, &verified).is_some());
        for extra in ["host.o", "app.rosetta.o", "staged/libblood_std-other.a"] {
            files.push(extra.into());
            assert!(covered(dir, "app", &files, &verified).is_none());
            files.pop();
        }
    }

    #[test]
    fn host_stamps_cover_library_edits_and_reject_relative_inputs() {
        let temp = crate::private_tmp::PrivateDir::new("host").unwrap();
        let path = temp.path().join("libexample.so");
        fs::write(&path, "original").unwrap();
        let modified = path.metadata().unwrap().modified().unwrap();
        let paths = BTreeSet::from([path.clone()]);
        let later = SystemTime::now() + Duration::from_secs(10);
        let missing = BTreeSet::new();
        let before = digest(&paths, &missing, later).unwrap();
        let new = temp.path().join("new");
        fs::write(&new, "modified").unwrap();
        fs::File::open(&new)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        fs::rename(new, &path).unwrap();
        assert_ne!(before, digest(&paths, &missing, later).unwrap());
        assert!(digest(&BTreeSet::from(["relative.a".into()]), &missing, later).is_none());
    }

    #[test]
    fn a_dangling_shadow_can_become_a_library_without_a_directory_edit() {
        for script in [None, Some("GROUP ( libtest.so )"), Some("INPUT ( -ltest )")] {
            let temp = crate::private_tmp::PrivateDir::new("shadow").unwrap();
            let root = temp.path();
            let first = root.join("first");
            let last = root.join("last");
            let external = root.join("outside");
            for dir in [&first, &last, &external] {
                fs::create_dir(dir).unwrap();
            }
            let target = external.join("target");
            std::os::unix::fs::symlink(&target, first.join("libtest.so")).unwrap();
            let chosen = last.join("libtest.so");
            fs::write(&chosen, b"\x7fELFtest").unwrap();
            let mut hosts = BTreeSet::from([chosen]);
            let lib = if let Some(text) = script {
                let path = first.join("libwrapper.so");
                fs::write(&path, text).unwrap();
                hosts.insert(path);
                "-lwrapper"
            } else {
                "-ltest"
            };
            let flags = [
                format!("-L{}", first.display()),
                "-L".into(),
                last.display().to_string(),
                lib.into(),
            ];
            let missing = search::resolve(&flags, &[], &mut hosts).unwrap();
            let later = SystemTime::now() + Duration::from_secs(10);
            let before = digest(&hosts, &BTreeSet::new(), later).unwrap();
            assert!(digest(&hosts, &missing, later).is_some());
            fs::write(target, b"anything").unwrap();
            assert_eq!(digest(&hosts, &BTreeSet::new(), later).unwrap(), before);
            assert!(digest(&hosts, &missing, later).is_none());
        }
    }

    #[test]
    fn ambiguous_searches_and_unexplained_dependencies_are_ineligible() {
        let temp = crate::private_tmp::PrivateDir::new("search").unwrap();
        let root = temp.path();
        let flags = [format!("-L{}", root.display()), "-ltest".into()];
        let lib = root.join("libtest.so");
        let archive = root.join("libtest.a");
        fs::write(&archive, b"!<arch>\n").unwrap();
        let try_lib =
            |path: &Path| search::resolve(&flags, &[], &mut BTreeSet::from([path.to_owned()]));
        assert!(try_lib(&archive).is_some());
        fs::write(&lib, b"SEARCH_DIR(/custom) INPUT ( -lfoo )").unwrap();
        assert!(try_lib(&archive).is_none());
        assert!(try_lib(&lib).is_none());
        fs::write(&lib, b"\x7fELFtest").unwrap();
        assert!(try_lib(&lib).is_some());
        let mut both = BTreeSet::from([lib, archive]);
        assert!(search::resolve(&flags, &[], &mut both).is_none());
    }
}
