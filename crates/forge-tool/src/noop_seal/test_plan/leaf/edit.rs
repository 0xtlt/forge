//! Keep one resolved edit per test plan. The executable and its debug
//! objects use normal store blobs. The small index is replaceable: a
//! missing, old, partial, or collected edit just costs a compiler call.

use super::*;

type Blob = (String, String, u64);
type Record = (String, String, Blob, Vec<Blob>);

fn blob(store: &store::Store, path: &Path) -> Option<Blob> {
    let name = path.file_name()?.to_str()?.to_owned();
    let sha = inputs::digest(path)?.to_hex().to_string();
    let size = fs::symlink_metadata(path).ok()?.len();
    store.ingest_file(path, &sha).ok()?;
    Some((name, sha, size))
}

/// An executable and its debug objects, all of them in the store.
pub(super) struct Edit {
    dir: String,
    binary: Blob,
    objects: Vec<Blob>,
}

pub(super) fn ingest(plan: &Plan, inv: &EligibleInvocation, target: &Path, binary: &Path) -> Option<Edit> {
    if !plan.portable {
        return None;
    }
    let dir = binary.parent()?;
    let mut files = Vec::new();
    if cfg!(target_os = "macos") {
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            if !objects::belongs_to(entry.file_name().to_str()?, binary.file_name()?.to_str()?) {
                continue;
            }
            if files.len() >= 1024 || !entry.file_type().ok()?.is_file() {
                return None;
            }
            files.push(entry.path());
        }
    }
    let store = store::Store::new(&plan.store);
    std::thread::scope(|s| {
        let objects = s.spawn(|| each(&files, MAX_THREADS, |path| blob(&store, path)));
        let bytes = read_capped(binary, 64 << 20).ok()?;
        let dep = binary.with_extension("d");
        if checkout_local_reason(&bytes, &inv.cwd, target, &dep).is_some()
            || target != plan.target && checkout_local_reason(&bytes, &plan.seal.cwd, &plan.target, &dep).is_some()
        {
            return None;
        }
        drop(bytes);
        let binary = blob(&store, binary)?;
        Some(Edit { dir: dir.file_name()?.to_str()?.to_owned(), binary, objects: objects.join().ok()?? })
    })
}

fn stage(store: &store::Store, blob: &Blob, dir: &Path, exec: bool) -> Option<store::StagedOutput> {
    let (rel, sha, size) = blob;
    if !store::valid_blob_id(sha) || !relative(Path::new(rel)) || Path::new(rel).components().count() != 1 {
        return None;
    }
    let dest = dir.join(rel);
    let output = store::Output { rel: rel.clone(), sha: sha.clone(), size: *size, exec };
    store.stage_output_with_policy(&output, dest, &mut Vec::new(), store::RestorePolicy::NoHardlink, None).ok()
}

/// The recorded edit for exactly these inputs, if there is one.
pub(super) fn find(plan: &Plan, key: &str, dest: &Path) -> Option<Edit> {
    if !plan.portable {
        return None;
    }
    let path = plan.seal.seal_path.with_extension("edit");
    let mut bytes = Vec::new();
    store::open_regular(&path).ok()?.take(512 << 10).read_to_end(&mut bytes).ok()?;
    let (body, checksum) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
    if blake3::hash(body).as_bytes() != checksum {
        return None;
    }
    let (recorded, dir, binary, objects): Record = serde_json::from_slice(body).ok()?;
    if recorded != key || binary.0 != dest.file_name()?.to_str()? || objects.len() > 1024 {
        return None;
    }
    Some(Edit { dir, binary, objects })
}

impl Edit {
    pub(super) fn record(self, plan: &Plan, key: &str) -> Option<()> {
        let data: Record = (key.into(), self.dir, self.binary, self.objects);
        let mut bytes = serde_json::to_vec(&data).ok()?;
        let checksum = blake3::hash(&bytes);
        bytes.extend(checksum.as_bytes());
        write_file_atomic(&plan.seal.seal_path.with_extension("edit"), &bytes).ok()
    }

    pub(super) fn restore(self, plan: &Plan, target: &Path, dest: &Path) -> Option<()> {
        let store = store::Store::new(&plan.store);
        let staged = stage(&store, &self.binary, dest.parent()?, true)?;
        let mut retained = None;
        if !self.objects.is_empty() {
            let id = self.dir.strip_prefix("forge-test-")?;
            if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            let unit = dest.parent()?.parent()?;
            let dir = PrivateDir::new_in(unit, "objects").ok()?;
            let stem = dest.file_name()?.to_str()?;
            each(&self.objects, MAX_THREADS, |object| {
                objects::belongs_to(&object.0, stem).then_some(())?;
                stage(&store, object, dir.path(), false)?.publish().ok()
            })?;
            let published = unit.join(self.dir);
            fs::rename(dir.path(), &published).ok()?;
            retained = Some(published);
        }
        #[cfg(target_os = "macos")]
        objects::archives(plan, target, staged.path())?;
        invalidate(target, &plan.fingerprint)?;
        staged.publish().ok()?;
        let _ = objects::retire(dest);
        if let Some(dir) = retained {
            objects::mark(&dir, dest)?;
        }
        noop_trace("restored compiled test edit");
        Some(())
    }
}
