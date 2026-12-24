use super::*;
use crate::store::tests::{incompressible_bytes, put_bytes_unit};

const CRATE: &str = "demo-1abc";
const SESSION: &str = "s-1000-2000-abcdef";
const FILE: &str = "nested/dep-graph.bin";

struct Fixture { dir: PathBuf, store: Store, k2: String }
impl Drop for Fixture { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.dir); } }

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = test_dir(name);
        let store = Store::open(&dir.join("store")).unwrap();
        Self { dir, store, k2: "2".repeat(64) }
    }

    fn stage(&self, src: &Path, chunked: bool) -> StagedIncrementalPack {
        let len = src.metadata().unwrap().len();
        self.store.stage_pack(CRATE, SESSION, &[(FILE.into(), src.into(), len)], (16 << 20, PackFormat::Forced(chunked)), 0, |_| false).unwrap().unwrap()
    }

    fn publish(&self, k1: &str, data: &[u8], chunked: bool) -> IncrementalSession {
        let src = self.dir.join("input");
        fs::write(&src, data).unwrap();
        assert!(self.store.write_incremental_pack(k1, &self.k2, self.stage(&src, chunked)).unwrap());
        self.store.read_incremental(k1, &self.k2).unwrap()
    }

    fn publish_auto(&self, rev: u8, data: &[u8]) -> io::Result<bool> {
        let (k1, k2) = ("a".repeat(64), format!("{rev:064x}"));
        put_bytes_unit(&self.store, &k1, &k2, "demo", b"compiled");
        let src = self.dir.join("input");
        fs::write(&src, data).unwrap();
        let staged = self.store.stage_incremental_pack(&k1, CRATE, SESSION, &[(FILE.into(), src, data.len() as u64)], 16 << 20, 0, |_| false)?.unwrap();
        assert!(matches!(staged.data, StagedData::Chunked(_)));
        self.store.write_incremental_pack(&k1, &k2, staged)
    }

    fn read_auto(&self, rev: u8) -> Option<IncrementalSession> { self.store.read_incremental(&"a".repeat(64), &format!("{rev:064x}")) }

    fn assert_restores(&self, session: &IncrementalSession, data: &[u8]) {
        let dst = self.dir.join("restored");
        assert!(self.store.restore_incremental_session(session, &dst).unwrap());
        assert_eq!(fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(), data);
        fs::remove_dir_all(dst).unwrap();
    }

    fn assert_cold(&self, session: &IncrementalSession) {
        let dst = self.dir.join("bad");
        assert!(self.store.restore_incremental_session(session, &dst).is_err());
        assert_eq!(fs::read_dir(dst.join(CRATE)).unwrap().count(), 0);
    }

    fn assert_tmp_empty(&self) { assert!(fs::read_dir(self.store.root.join("tmp")).ok().is_none_or(|mut d| d.next().is_none())); }
}

fn block_shard(f: &Fixture, staged: &StagedIncrementalPack) -> PathBuf {
    let StagedData::Chunked(data) = &staged.data else { panic!() };
    let id = data.order.iter().find(|id| id[..2] != staged.pack.sha[..2]).unwrap();
    let shard = path(&f.store, id).parent().unwrap().to_owned();
    fs::create_dir_all(shard.parent().unwrap()).unwrap();
    fs::write(&shard, b"blocked").unwrap();
    shard
}

#[test]
fn rejects_bad_records_and_frames_without_installing_partial_files() {
    let f = Fixture::new("chunk-corruption");
    let key = "a".repeat(64);
    put_bytes_unit(&f.store, &key, &f.k2, "demo", b"compiled");
    let session = f.publish(&key, &incompressible_bytes(2 * BLOCK, 7), true);
    let IncrementalPayload::V3(pack, ids) = &session.payload else { panic!() };
    assert_eq!(f.store.peek_incremental_crate_dir(&key, &f.k2).as_deref(), Some(CRATE));
    assert!(f.store.verify(true).problems.is_empty());

    let rec = session.to_text();
    for bad in [
        rec.replace(&ids[0], "../escape"),
        rec.replace(&format!("\t{}\t", pack.raw_bytes), &format!("\t{}\t", RAW_LIMIT + 1)),
        rec.replace("end\n", &format!("chunk\t{}\n", ids[0]).repeat(MAX_BLOCKS + 1)) + "end\n",
        rec.replace("forge-incr\t3", "forge-incr\t2"),
    ] { assert!(IncrementalSession::parse(&bad).is_none()); }
    let oversized = f.dir.join("oversized");
    fs::write(&oversized, format!("{rec}{}", "x".repeat(MAX_CHUNK_RECORD as usize))).unwrap();
    assert!(read_incremental_text(&oversized).is_err());

    let (mut wrong_size, mut reordered) = (session.clone(), session.clone());
    if let IncrementalPayload::V3(meta, _) = &mut wrong_size.payload { meta.raw_bytes += 1; }
    if let IncrementalPayload::V3(_, blocks) = &mut reordered.payload { blocks.swap(1, 2); }
    f.assert_cold(&wrong_size);
    f.assert_cold(&reordered);

    let last = path(&f.store, ids.last().unwrap());
    let good = fs::read(&last).unwrap();
    fs::remove_file(&last).unwrap();
    f.assert_cold(&session);
    #[cfg(unix)]
    {
        let copy = f.dir.join("copy");
        fs::write(&copy, &good).unwrap();
        std::os::unix::fs::symlink(&copy, &last).unwrap();
        f.assert_cold(&session);
        fs::remove_file(&last).unwrap();
    }
    for bad in [
        good[..good.len() - 1].to_vec(),
        [good.as_slice(), &zstd::bulk::compress(&[], 1).unwrap()].concat(),
        zstd::bulk::compress(&vec![0; BLOCK + 1], 1).unwrap(),
        vec![0; MAX_ENCODED as usize + 1],
        fs::read(path(&f.store, &ids[1])).unwrap(),
    ] {
        fs::write(&last, bad).unwrap();
        f.assert_cold(&session);
    }
    assert!(f.store.verify(false).quarantined >= 2 && f.store.read_incremental(&key, &f.k2).is_none());
    assert!(f.store.manifests(&key).count() == 1 && f.store.verify(true).problems.is_empty());
}

#[test]
fn staging_limits_leaks_and_busy_gc_leave_no_objects() {
    let f = Fixture::new("chunk-bounds");
    let src = f.dir.join("input");
    let mut bytes = vec![0; BLOCK + 4];
    bytes[BLOCK - 2..BLOCK + 2].copy_from_slice(b"leak");
    fs::write(&src, &bytes).unwrap();
    let len = bytes.len() as u64;
    let refuse = |size, limit, needle| {
        f.store.stage_pack(CRATE, SESSION, &[(FILE.into(), src.clone(), size)], (limit, PackFormat::Forced(true)), needle, |d| needle == 4 && d.windows(4).any(|s| s == b"leak")).unwrap().err()
    };
    assert_eq!(refuse(len, 1 << 20, 4), Some(PackRefusal::Leak));
    assert_eq!(refuse(len, 1 << 20, usize::MAX), Some(PackRefusal::Unusable));
    assert_eq!(refuse(len - 1, 1 << 20, 0), Some(PackRefusal::Unusable));
    assert_eq!(refuse(RAW_LIMIT + 1, 1 << 20, 0), Some(PackRefusal::TooLarge));
    assert!(f.store.stage_pack(CRATE, SESSION, &[(FILE.into(), src.clone(), len)], (1, PackFormat::Forced(true)), 0, |_| false).is_err_and(|e| e.kind() == io::ErrorKind::FileTooLarge));

    let _gc = f.store.incr_lock(true, true).unwrap().unwrap();
    assert!(!f.store.write_incremental_pack(&"1".repeat(64), &f.k2, f.stage(&src, true)).unwrap());
    assert_eq!(f.store.incr_pack_entries().count(), 0);
    f.assert_tmp_empty();
}

#[test]
fn gc_accounts_shared_blocks_once_and_separates_v2_v3_objects() {
    for full in [false, true] {
        let f = Fixture::new("chunk-gc");
        let (a, b, mut bytes) = ("a".repeat(64), "b".repeat(64), incompressible_bytes(2 * BLOCK, 19));
        for key in [&a, &b] {
            put_bytes_unit(&f.store, key, &f.k2, "demo", b"compiled");
            bytes[0] ^= if key == &a { 1 } else { 2 };
            f.publish(key, &bytes, true);
        }
        let newest = f.store.read_incremental(&b, &f.k2).unwrap();
        let IncrementalPayload::V3(pack, _) = &newest.payload else { panic!() };
        let disk = f.store.status().incr_bytes;
        assert!(f.store.incr_pack_entries().count() == 4 && disk < pack.compressed_bytes * 2);
        fs::File::options().write(true).open(f.store.incr_path(&a, &f.k2)).unwrap().set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
        let sweep = |budget| {
            if full { f.store.gc_with_incr_budget(&GcOpts { older_than: None, max_bytes: None, all: false }, budget).unwrap(); }
            else { assert_eq!(f.store.gc_incremental(budget).unwrap().unwrap().bytes_left, f.store.status().incr_bytes); }
        };
        sweep(disk);
        assert_eq!(f.store.status().incr_sessions, 2);
        sweep(disk - 1);
        assert!(f.store.read_incremental(&a, &f.k2).is_none() && f.store.status().incr_bytes == pack.compressed_bytes);
        f.assert_restores(&newest, &bytes);
        sweep(0);
        assert_eq!((f.store.incr_pack_entries().count(), f.store.status().units), (0, 2));
    }

    // Same stream digest as V2 `.zst` and single-block V3 `.chunk` are accounted distinctly.
    let f = Fixture::new("chunk-mixed");
    let (a, b, data) = ("a".repeat(64), "b".repeat(64), incompressible_bytes(64 << 10, 87));
    for key in [&a, &b] { put_bytes_unit(&f.store, key, &f.k2, "demo", b"compiled"); }
    let (solid, chunks) = (f.publish(&a, &data, false), f.publish(&b, &data, true));
    let IncrementalPayload::V3(pack, ids) = &chunks.payload else { panic!() };
    assert_eq!((solid.pack_sha(), ids.as_slice(), f.store.incr_pack_entries().count()), (Some(pack.sha.as_str()), std::slice::from_ref(&pack.sha), 2));
    assert!(f.store.verify(true).problems.is_empty());
    fs::File::options().write(true).open(f.store.incr_path(&a, &f.k2)).unwrap().set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
    let r = f.store.gc_with_incr_budget(&GcOpts { older_than: None, max_bytes: Some(pack.compressed_bytes + 8192), all: false }, DEFAULT_INCR_MAX_BYTES).unwrap();
    assert_eq!((r.units_removed, f.store.read_incremental(&a, &f.k2).is_none(), f.store.status().incr_bytes), (0, true, pack.compressed_bytes));
    f.assert_restores(&chunks, &data);
}

#[test]
fn concurrent_publish_and_restore_see_complete_sessions() {
    let f = Fixture::new("chunk-race");
    let (src, bytes, key) = (f.dir.join("input"), incompressible_bytes(2 * BLOCK, 71), "a".repeat(64));
    fs::write(&src, &bytes).unwrap();
    f.store.write_file(&path(&f.store, &hash::hex_of(&bytes[BLOCK..])), b"truncated").unwrap();
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for i in 0..4 {
            let (f, src, bytes, key, barrier) = (&f, &src, &bytes, &key, &barrier);
            scope.spawn(move || {
                let staged = f.stage(src, true);
                barrier.wait();
                assert!(f.store.write_incremental_pack(key, &f.k2, staged).unwrap());
                let dst = f.dir.join(i.to_string());
                assert!(f.store.restore_incremental_session(&f.store.read_incremental(key, &f.k2).unwrap(), &dst).unwrap());
                assert_eq!(&fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(), bytes);
            });
        }
    });
    assert_eq!(f.store.incr_pack_entries().count(), 3);
    f.assert_tmp_empty();
}

#[test]
fn projection_refuses_far_oversized_and_preserves_marginal_sessions() {
    let f = Fixture::new("chunk-projection");
    let (src, key, random) = (f.dir.join("input"), "a".repeat(64), incompressible_bytes(40 * BLOCK, 11));
    let size = random.len() as u64;
    let stage_with = |sz: u64, limit: u64| {
        let scanned = std::cell::Cell::new(0usize);
        let staged = f.store.stage_incremental_pack(&key, CRATE, SESSION, &[(FILE.into(), src.clone(), sz)], limit, 0, |d| { scanned.set(scanned.get() + d.len()); false }).unwrap();
        (staged, scanned.get())
    };
    let mixed = |blocks: usize| {
        let mut data = vec![0; random.len()];
        for i in 0..blocks {
            let at = i * 40 / blocks * BLOCK;
            data[at..at + BLOCK].copy_from_slice(&random[at..at + BLOCK]);
        }
        data
    };

    for data in [random.clone(), mixed(24)] {
        fs::write(&src, &data).unwrap();
        let (s, n) = stage_with(size, 16 << 20);
        assert_eq!((s.err(), n), (Some(PackRefusal::TooLarge), 0));
    }
    for data in [mixed(12), random[..5 * BLOCK].repeat(8)] {
        fs::write(&src, &data).unwrap();
        let (s, n) = stage_with(size, 16 << 20);
        assert!(n == data.len() && f.store.write_incremental_pack(&key, &f.k2, s.ok().unwrap()).unwrap());
        f.assert_restores(&f.store.read_incremental(&key, &f.k2).unwrap(), &data);
    }
    fs::write(&src, mixed(16)).unwrap();
    let (s, n) = stage_with(size, 16 << 20);
    assert!(s.err() == Some(PackRefusal::TooLarge) && n > 0);
    fs::write(&src, &random[..BLOCK]).unwrap();
    assert_eq!(stage_with(size, 16 << 20).0.err(), Some(PackRefusal::Unusable));
    fs::remove_file(&src).unwrap();
    assert_eq!(stage_with(size, 16 << 20).0.err(), Some(PackRefusal::Unusable));

    let paths: Vec<_> = random.chunks(20_011).enumerate().map(|(i, p)| {
        let fp = f.dir.join(format!("s{i:05}"));
        fs::write(&fp, if i % 2 == 0 { p } else { &[] }).unwrap();
        fp
    }).collect();
    let small: Vec<_> = paths.iter().map(|p| ("", p.as_path(), p.metadata().unwrap().len())).collect();
    let sraw: u64 = small.iter().map(|s| s.2).sum();
    assert!(project(&small, sraw).unwrap().unwrap().abs_diff(sraw) < sraw / 50);
    f.assert_tmp_empty();
}

#[test]
fn alignment_auto_selection_and_solid_fallback() {
    // 1. Earlier file changes never shift aligned >= 1 MiB payloads.
    let f = Fixture::new("chunk-align");
    let (large, small, block) = (f.dir.join("large"), f.dir.join("small"), incompressible_bytes(BLOCK, 22));
    fs::write(&large, block.repeat(2)).unwrap();
    for n in [0usize, 127] {
        fs::write(&small, vec![7; n]).unwrap();
        let files = [(FILE.into(), large.clone(), 2 * BLOCK as u64), ("a".into(), small.clone(), n as u64)];
        let staged = f.store.stage_pack(CRATE, SESSION, &files, (16 << 20, PackFormat::Forced(true)), 0, |_| false).unwrap().unwrap();
        assert!(f.store.write_incremental_pack(&format!("{n:064x}"), &f.k2, staged).unwrap());
    }
    assert_eq!(f.store.incr_pack_entries().count(), 3);
    fs::remove_file(path(&f.store, &hash::hex_of(&block))).unwrap();
    let gc = f.store.gc_incremental(DEFAULT_INCR_MAX_BYTES).unwrap().unwrap();
    assert_eq!((gc.sessions_removed, gc.packs_removed, gc.bytes_left), (2, 2, 0));

    // 2. Auto-selection seeds V3, shares edits, falls back to V2 on non-overlap, and resumes V3.
    let f = Fixture::new("chunk-auto");
    let (key, src) = ("a".repeat(64), f.dir.join("input"));
    let pub_auto = |rev: u8, data: &[u8]| {
        fs::write(&src, data).unwrap();
        let k2 = format!("{rev:064x}");
        let staged = f.store.stage_incremental_pack(&key, CRATE, SESSION, &[(FILE.into(), src.clone(), data.len() as u64)], 16 << 20, 0, |_| false).unwrap().unwrap();
        assert!(f.store.write_incremental_pack(&key, &k2, staged).unwrap());
        let s = f.store.read_incremental(&key, &k2).unwrap();
        f.assert_restores(&s, data);
        s.payload
    };
    let mut data = incompressible_bytes(8 * BLOCK, 93);
    assert!(matches!(pub_auto(0, &data[..BLOCK]), IncrementalPayload::V2(_)));
    assert!(matches!(pub_auto(1, &data), IncrementalPayload::V3(..)));
    let before = f.store.status().incr_bytes;
    data[0] ^= 1;
    assert!(matches!(pub_auto(2, &data), IncrementalPayload::V3(..)) && f.store.status().incr_bytes - before < 2 * BLOCK as u64);
    data.rotate_right(1);
    assert!(matches!(pub_auto(3, &data), IncrementalPayload::V2(_)));
    assert!(matches!(pub_auto(4, &incompressible_bytes(8 * BLOCK, 94)), IncrementalPayload::V2(_)));
    data.rotate_left(1);
    assert!(matches!(pub_auto(5, &data), IncrementalPayload::V3(..)));

    // 3. Late shard link failure rebuilds V2 from scanned staged blocks and enforces solid budget.
    let f = Fixture::new("chunk-fallback");
    let (src, rep) = (f.dir.join("input"), incompressible_bytes(BLOCK, 20).repeat(4));
    fs::write(&src, &rep).unwrap();
    let files = [(FILE.into(), src.clone(), rep.len() as u64)];
    let stage_lim = |lim| f.store.stage_incremental_pack(&key, CRATE, SESSION, &files, lim, 0, |_| false).unwrap().unwrap();
    let (capped, staged) = (stage_lim(2 << 20), stage_lim(16 << 20));
    let shard = block_shard(&f, &staged);
    fs::write(&src, b"changed after leak scan").unwrap();
    assert!(f.store.write_incremental_pack(&key, &f.k2, capped).is_err_and(|e| e.kind() == io::ErrorKind::FileTooLarge));
    assert!(f.store.write_incremental_pack(&key, &f.k2, staged).unwrap());
    fs::remove_file(shard).unwrap();
    let session = f.store.read_incremental(&key, &f.k2).unwrap();
    assert!(matches!(session.payload, IncrementalPayload::V2(_)));
    f.assert_restores(&session, &rep);
    f.store.gc_incremental(DEFAULT_INCR_MAX_BYTES).unwrap().unwrap();
    assert_eq!(f.store.incr_pack_entries().count(), 1);
    f.assert_tmp_empty();
}

#[test]
fn sampling_repair_reencoded_lengths_and_read_budget() {
    // 1. Sampling still selects damaged shared blocks; auto-publish repairs them preserving rev 0.
    for damage in [vec![], vec![0; MAX_ENCODED as usize + 1]] {
        let f = Fixture::new("sample-repair");
        let old = incompressible_bytes(8 * BLOCK, 31);
        assert!(f.publish_auto(0, &old).unwrap());
        for raw in old[BLOCK..].chunks(BLOCK) { fs::write(path(&f.store, &hash::hex_of(raw)), &damage).unwrap(); }
        let mut new = old.clone();
        new[0] ^= 1;
        assert!(f.publish_auto(1, &new).unwrap());
        let s1 = f.read_auto(1).unwrap();
        assert!(matches!(s1.payload, IncrementalPayload::V3(..)) && f.store.verify(true).problems.is_empty());
        f.assert_restores(&s1, &new);
        f.assert_restores(&f.read_auto(0).unwrap(), &old);
    }

    // 2. Repair requires verified staged bytes, replaces atomically, and leaves valid blocks untouched.
    let f = Fixture::new("repair-validation");
    let (key, next, data) = ("a".repeat(64), "b".repeat(64), incompressible_bytes(2 * BLOCK, 13));
    let session = f.publish(&key, &data, true);
    let id = hash::hex_of(&data[BLOCK..]);
    let (dest, src) = (path(&f.store, &id), f.dir.join("input"));
    let original = fs::read(&dest).unwrap();
    let bad = f.stage(&src, true);
    let StagedData::Chunked(temp) = &bad.data else { panic!() };
    fs::write(&temp.files[&id].path, zstd::bulk::compress(b"wrong", 1).unwrap()).unwrap();
    fs::write(&dest, b"broken").unwrap();
    assert!(f.store.write_incremental_pack(&key, &next, bad).is_err() && fs::read(&dest).unwrap() == b"broken");
    for corrupt in [original[..original.len() / 2].to_vec(), zstd::bulk::compress(b"wrong", 1).unwrap()] {
        fs::write(&dest, &corrupt).unwrap();
        let other = f.dir.join("old-inode");
        fs::hard_link(&dest, &other).unwrap();
        assert!(f.store.write_incremental_pack(&key, &next, f.stage(&src, true)).unwrap());
        assert_eq!((fs::read(&other).unwrap(), fs::read(&dest).unwrap()), (corrupt, original.clone()));
        fs::remove_file(other).unwrap();
    }
    let identity = FileIdentity::from_path(&dest);
    assert!(f.store.write_incremental_pack(&key, &next, f.stage(&src, true)).unwrap());
    assert_eq!(FileIdentity::from_path(&dest), identity);
    f.assert_restores(&session, &data);

    // 3. Re-encoded repairs with larger (19 -> 1) and smaller (-7 -> 1) frames keep older sessions & GC accurate.
    let block = |seed: usize| -> Vec<u8> { (0..BLOCK).map(|i| b"the quick brown fox jumps"[(i * i / 7 + i / 90 + seed) % 25]).collect() };
    for level in [19, -7] {
        let f = Fixture::new("repair-len");
        let rev = |r: u8| [block(usize::from(r)), block(7), block(9)].concat();
        let old = rev(0);
        for raw in old.chunks(BLOCK) { f.store.write_file(&path(&f.store, &hash::hex_of(raw)), &zstd::bulk::compress(raw, level).unwrap()).unwrap(); }
        let pub_rev = |r: u8| { let k = format!("{r:064x}"); put_bytes_unit(&f.store, &k, &f.k2, "demo", b"compiled"); f.publish(&k, &rev(r), true) };
        let first = pub_rev(0);
        let shared = path(&f.store, &hash::hex_of(&old[BLOCK..2 * BLOCK]));
        let before = shared.metadata().unwrap().len();
        fs::write(&shared, []).unwrap();
        f.assert_cold(&first);
        let second = pub_rev(1);
        assert!(if level > 1 { shared.metadata().unwrap().len() > before } else { shared.metadata().unwrap().len() < before });
        f.assert_restores(&first, &old);
        f.assert_restores(&second, &rev(1));
        assert!(f.store.verify(true).problems.is_empty());
        let disk = f.store.status().incr_bytes;
        assert!(f.store.gc_incremental(disk).unwrap().unwrap().sessions_kept == 2 && f.store.gc_incremental(disk - 1).unwrap().unwrap().sessions_removed > 0);
    }

    // 4. Reader stops at compressed read budget, charging each distinct block once.
    let f = Fixture::new("read-budget");
    let rep = incompressible_bytes(2 * BLOCK, 5);
    let sess = f.publish(&key, &[&rep[..], &rep[..]].concat(), true);
    let IncrementalPayload::V3(pack, ids) = &sess.payload else { panic!() };
    let read = |budget| io::copy(&mut Reader { store: &f.store, ids: ids.iter(), seen: Default::default(), budget, block: io::Cursor::default() }, &mut io::sink());
    assert!(read(pack.compressed_bytes).unwrap() > 4 * BLOCK as u64);
    assert!(read(pack.compressed_bytes - 1).is_err_and(|e| e.kind() == io::ErrorKind::InvalidData));
}

#[cfg(unix)]
#[test]
fn unusable_blocks_fall_back_to_solid_packs_and_stay_untouched() {
    for kind in ["unreadable", "link", "directory"] {
        if kind == "unreadable" && running_as_root() { continue; }
        let f = Fixture::new("repair-unusable");
        let mut data = incompressible_bytes(8 * BLOCK, 77);
        assert!(f.publish_auto(0, &data).unwrap());
        let dest = path(&f.store, &hash::hex_of(&data[4 * BLOCK..5 * BLOCK]));
        let (good, other) = (fs::read(&dest).unwrap(), f.dir.join("other"));
        match kind {
            "unreadable" => fs::set_permissions(&dest, fs::Permissions::from_mode(0o000)).unwrap(),
            "link" => { fs::rename(&dest, &other).unwrap(); std::os::unix::fs::symlink(&other, &dest).unwrap(); }
            _ => { fs::rename(&dest, &other).unwrap(); fs::create_dir(&dest).unwrap(); }
        }
        let id_of = |p: &Path| { let m = fs::symlink_metadata(p).unwrap(); (m.ino(), m.mode(), m.len(), m.mtime_nsec()) };
        let (before, first) = (id_of(&dest), f.read_auto(0).unwrap());
        f.assert_cold(&first);
        for rev in 1..=2 {
            data[0] = data[0].wrapping_add(1);
            assert!(f.publish_auto(rev, &data).unwrap());
            let sess = f.read_auto(rev).unwrap();
            assert!(matches!(sess.payload, IncrementalPayload::V2(_)) && id_of(&dest) == before);
            f.assert_restores(&sess, &data);
        }
        match kind {
            "unreadable" => {
                let r = f.store.verify(false);
                assert!(r.quarantined == 0 && r.not_moved > 0);
                fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
            }
            "link" => { fs::remove_file(&dest).unwrap(); fs::rename(&other, &dest).unwrap(); }
            _ => { fs::remove_dir(&dest).unwrap(); fs::rename(&other, &dest).unwrap(); }
        }
        assert_eq!(fs::read(&dest).unwrap(), good);
        data[0] = data[0].wrapping_sub(2);
        f.assert_restores(&first, &data);
        data[0] = data[0].wrapping_add(3);
        assert!(f.publish_auto(3, &data).unwrap() && matches!(f.read_auto(3).unwrap().payload, IncrementalPayload::V3(..)));
    }
}

#[test]
fn transient_failures_may_persist_and_audit_disappearance() {
    let f = Fixture::new("repair-transient");
    let mut data = incompressible_bytes(4 * BLOCK, 57);
    assert!(f.publish_auto(0, &data).unwrap());
    let dest = path(&f.store, &hash::hex_of(&data[3 * BLOCK..]));
    fs::write(&dest, b"broken").unwrap();
    data[0] ^= 1;
    let busy = f.store.open_control_file("incr-repair.lock").unwrap();
    busy.lock().unwrap();
    assert!(f.publish_auto(1, &data).is_err_and(|e| e.kind() == io::ErrorKind::WouldBlock));
    assert!(fs::read(&dest).unwrap() == b"broken" && f.read_auto(1).is_none());
    busy.unlock().unwrap();
    assert!(f.publish_auto(1, &data).unwrap());
    let sess = f.read_auto(1).unwrap();
    assert!(matches!(sess.payload, IncrementalPayload::V3(..)));
    f.assert_restores(&sess, &data);

    assert!(may_persist(&dest, &io::ErrorKind::PermissionDenied.into()));
    for k in [io::ErrorKind::WouldBlock, io::ErrorKind::Interrupted, io::ErrorKind::StorageFull, io::ErrorKind::OutOfMemory, io::ErrorKind::InvalidData, io::ErrorKind::Other] {
        assert!(!may_persist(&dest, &k.into()));
    }
    #[cfg(unix)]
    {
        assert!(may_persist(&dest, &io::Error::from_raw_os_error(libc::EIO)));
        for errno in [libc::EMFILE, libc::ENFILE, libc::ENOMEM, libc::ENOSPC] { assert!(!may_persist(&dest, &io::Error::from_raw_os_error(errno))); }
    }

    let f = Fixture::new("repair-audit");
    let key = "a".repeat(64);
    put_bytes_unit(&f.store, &key, &f.k2, "demo", b"compiled");
    let s = f.publish(&key, b"synthetic", true);
    let IncrementalPayload::V3(_, ids) = &s.payload else { panic!() };
    let entry = f.store.incr_pack_entries().next().unwrap();
    f.store.gc_incremental(0).unwrap().unwrap();
    assert!(!entry.path().exists());
    audit_entry(&entry, &ids[0]).unwrap();
    f.store.write_incremental(&key, &f.k2, &s).unwrap();
    let audit = f.store.verify(true);
    assert!(audit.problems.len() == 1 && audit.problems[0].contains("missing or damaged incremental chunks"));
}
