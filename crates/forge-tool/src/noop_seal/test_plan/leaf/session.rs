//! A read-only seed for rustc's incremental cache. Only capture a session
//! created in our own private directory. Never rename or prune a session
//! created by Cargo. The seed belongs to this build unit and disappears
//! with its target directory.

use super::*;

/// A file of the session: its name, the digest of the bytes kept in the
/// seed, and its size once unpacked.
type Part = (String, String, u64);
pub(super) type Seed = (String, String, Vec<Part>);
const LIMIT: u64 = 128 << 20;
const PACKED: &str = "forge-incremental";

fn part_name(name: &str) -> bool {
    relative(Path::new(name))
        && Path::new(name).components().count() == 1
        && (name.ends_with(".bin") || name.ends_with(".o"))
}

/// Largest first, so that no worker starts the longest one last.
fn bounded(parts: &mut [Part]) -> Option<u64> {
    if parts.len() > 1024 || !parts.iter().all(|(name, ..)| part_name(name)) {
        return None;
    }
    parts.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let size = parts.iter().try_fold(0u64, |sum, part| sum.checked_add(part.2))?;
    (size <= LIMIT).then_some(size)
}

fn pack(from: &Path, to: &Path) -> Option<Vec<Part>> {
    let mut parts = Vec::new();
    for entry in fs::read_dir(from).ok()? {
        let entry = entry.ok()?;
        if !entry.file_type().ok()?.is_file() || parts.len() > 1024 {
            return None;
        }
        parts.push((entry.file_name().into_string().ok()?, String::new(), entry.metadata().ok()?.len()));
    }
    let level = if bounded(&mut parts)? < 8 << 20 { 9 } else { 1 };
    each(&parts, MAX_THREADS, |(name, _, size)| {
        let (src, dst) = (from.join(name), to.join(name));
        let hash = if name.ends_with(".bin") {
            let bytes = read_capped(&src, LIMIT).ok()?;
            if bytes.len() as u64 != *size {
                return None;
            }
            let bytes = zstd::bulk::compress(&bytes, level).ok()?;
            fs::write(dst, &bytes).ok()?;
            blake3::hash(&bytes)
        } else {
            store::clone_or_copy(&src, &dst).ok()?;
            inputs::digest(&dst, None)?
        };
        Some((name.clone(), hash.to_hex().to_string(), *size))
    })
}

/// Bytes are checked before they are unpacked.
fn unpack(parts: &[Part], from: &Path, to: &Path) -> Option<()> {
    let mut parts = parts.to_vec();
    bounded(&mut parts)?;
    each(&parts, MAX_THREADS, |(name, hash, size)| {
        let (src, dst) = (from.join(name), to.join(name));
        if name.ends_with(".bin") {
            let bytes = read_capped(&src, LIMIT).ok()?;
            if blake3::hash(&bytes).to_hex().as_str() != hash {
                return None;
            }
            let bytes = zstd::bulk::decompress(&bytes, usize::try_from(*size).ok()?).ok()?;
            if bytes.len() as u64 != *size {
                return None;
            }
            fs::write(dst, bytes).ok()
        } else {
            store::clone_or_copy(&src, &dst).ok()?;
            (inputs::digest(&dst, None)?.to_hex().as_str() == hash).then_some(())
        }
    })
    .map(drop)
}

pub(super) fn save(session: &Path, unit: &Path) -> Option<Seed> {
    let (krate, name, dir) = wrapper::locate_finalized_session(&session.with_extension("incremental"))?;
    let tmp = PrivateDir::new_in(unit, "incr").ok()?;
    let parts = pack(&dir, tmp.path())?;
    fs::rename(tmp.path(), unit.join(PACKED)).ok()?;
    Some((krate, name, parts))
}

pub(super) fn restore(seed: &Seed, unit: &Path, incr: &Path) -> Option<()> {
    let (krate, name, parts) = seed;
    if !relative(Path::new(krate))
        || !store::is_finalized_session_name(name)
        || !relative(Path::new(name))
        || Path::new(name).components().count() != 1
        || Path::new(krate).components().count() != 1
    {
        return None;
    }
    ensure_dir(incr)?;
    let dest = incr.join(krate);
    if fs::symlink_metadata(&dest).is_ok() {
        return None;
    }
    let tmp = PrivateDir::new_in(incr, "session").ok()?;
    let staged = tmp.path().join(name);
    fs::create_dir(&staged).ok()?;
    tmp.create_file(&store::incremental_session_lock_name(name)?).ok()?;
    unpack(parts, &unit.join(PACKED), &staged)?;
    fs::rename(tmp.path(), dest).ok()?;
    noop_trace("restored private test session");
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_restores_its_bytes_and_refuses_any_others() {
        let tmp = PrivateDir::new("seed").unwrap();
        let dir = |name: &str| {
            let dir = tmp.path().join(name);
            fs::create_dir(&dir).unwrap();
            dir
        };
        let (from, packed) = (dir("from"), dir("packed"));
        let graph: Vec<u8> = (0..300_000u32).flat_map(|i| (i / 7).to_le_bytes()).collect();
        for (name, bytes) in [("dep-graph.bin", &graph[..]), ("empty.bin", b""), ("unit.o", b"object")] {
            fs::write(from.join(name), bytes).unwrap();
        }
        let parts = pack(&from, &packed).unwrap();
        assert!(fs::metadata(packed.join("dep-graph.bin")).unwrap().len() < graph.len() as u64 / 2);
        let to = dir("to");
        unpack(&parts, &packed, &to).unwrap();
        for (name, ..) in &parts {
            assert_eq!(fs::read(from.join(name)).unwrap(), fs::read(to.join(name)).unwrap(), "{name}");
        }
        for (i, (name, ..)) in parts.iter().enumerate() {
            let good = fs::read(packed.join(name)).unwrap();
            let mut bad = good.clone();
            *bad.last_mut().unwrap() ^= 1;
            fs::write(packed.join(name), bad).unwrap();
            assert!(unpack(&parts, &packed, &dir(&format!("bad-{i}"))).is_none(), "{name}");
            fs::write(packed.join(name), good).unwrap();
        }
        for name in ["../escape.bin", "/escape.o", "a/b.o", "session.lock"] {
            let mut parts = parts.clone();
            parts[0].0 = name.into();
            assert!(unpack(&parts, &packed, tmp.path()).is_none(), "{name}");
        }
        let mut long = parts.clone();
        long[0].2 = LIMIT + 1;
        assert!(unpack(&long, &packed, &dir("long")).is_none());
        fs::write(from.join("unknown"), "").unwrap();
        assert!(pack(&from, &dir("unknown")).is_none());
    }
}
