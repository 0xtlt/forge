use super::*;
use crate::store::tests::{incompressible_bytes, put_bytes_unit};

const CRATE: &str = "demo-1abc";
const SESSION: &str = "s-1000-2000-abcdef";
const FILE: &str = "nested/dep-graph.bin";

struct Fixture {
    dir: PathBuf,
    store: Store,
    k2: String,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = test_dir(name);
        let store = Store::open(&dir.join("store")).unwrap();
        Self {
            dir,
            store,
            k2: "2".repeat(64),
        }
    }

    fn stage(&self, src: &Path, chunked: bool) -> StagedIncrementalPack {
        self.store
            .stage_pack(
                CRATE,
                SESSION,
                &[(FILE.into(), src.into(), src.metadata().unwrap().len())],
                (16 << 20, PackFormat::Forced(chunked)),
                0,
                |_| false,
            )
            .unwrap()
            .unwrap()
    }

    fn publish(&self, k1: &str, data: &[u8], chunked: bool) -> IncrementalSession {
        let src = self.dir.join("input");
        fs::write(&src, data).unwrap();
        let staged = self.stage(&src, chunked);
        assert!(
            self.store
                .write_incremental_pack(k1, &self.k2, staged)
                .unwrap()
        );
        self.store.read_incremental(k1, &self.k2).unwrap()
    }

    fn assert_cold(&self, session: &IncrementalSession) {
        let dst = self.dir.join("bad");
        assert!(
            self.store
                .restore_incremental_session(session, &dst)
                .is_err()
        );
        assert_eq!(fs::read_dir(dst.join(CRATE)).unwrap().count(), 0);
    }
}

#[test]
fn rejects_bad_records_and_frames_without_installing_partial_files() {
    let f = Fixture::new("chunk-corruption");
    let store = &f.store;
    let key = "a".repeat(64);
    put_bytes_unit(store, &key, &f.k2, "demo", b"compiled");
    let session = f.publish(&key, &incompressible_bytes(2 * BLOCK, 7), true);
    let IncrementalPayload::V3(pack, ids) = &session.payload else {
        panic!()
    };
    assert_eq!(
        store.peek_incremental_crate_dir(&key, &f.k2).as_deref(),
        Some(CRATE)
    );
    assert!(store.verify(true).problems.is_empty());
    let record = session.to_text();
    for bad in [
        record.replace(&ids[0], "../escape"),
        record.replace(
            &format!("\t{}\t", pack.raw_bytes),
            &format!("\t{}\t", RAW_LIMIT + 1),
        ),
        record.replace(
            "end\n",
            &format!("chunk\t{}\n", ids[0]).repeat(MAX_BLOCKS + 1),
        ) + "end\n",
        record.replace("forge-incr\t3", "forge-incr\t2"),
    ] {
        assert!(IncrementalSession::parse(&bad).is_none());
    }
    let oversized = f.dir.join("oversized-record");
    fs::write(
        &oversized,
        format!("{record}{}", "x".repeat(MAX_CHUNK_RECORD as usize)),
    )
    .unwrap();
    assert!(read_incremental_text(&oversized).is_err());
    let mut wrong_size = session.clone();
    if let IncrementalPayload::V3(meta, _) = &mut wrong_size.payload {
        meta.compressed_bytes += 1;
    }
    f.assert_cold(&wrong_size);
    let mut reordered = session.clone();
    if let IncrementalPayload::V3(_, blocks) = &mut reordered.payload {
        blocks.swap(1, 2);
    }
    f.assert_cold(&reordered);
    let last = path(store, ids.last().unwrap());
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
        fs::read(path(store, &ids[1])).unwrap(),
    ] {
        fs::write(&last, bad).unwrap();
        f.assert_cold(&session);
    }
    // Explicit verification still quarantines damaged objects if no later
    // publication has repaired them.
    assert!(store.verify(false).quarantined >= 2);
    assert!(store.read_incremental(&key, &f.k2).is_none());
    assert_eq!(store.manifests(&key).count(), 1);
    assert!(store.verify(true).problems.is_empty());
}

#[test]
fn staging_limits_leaks_and_busy_gc_leave_no_objects() {
    let f = Fixture::new("chunk-bounds");
    let store = &f.store;
    let src = f.dir.join("input");
    let mut bytes = vec![0; BLOCK + 4];
    bytes[BLOCK - 2..BLOCK + 2].copy_from_slice(b"leak");
    fs::write(&src, &bytes).unwrap();
    let len = bytes.len() as u64;
    let refuse = |size, limit, needle| {
        store
            .stage_pack(
                CRATE,
                SESSION,
                &[(FILE.into(), src.clone(), size)],
                (limit, PackFormat::Forced(true)),
                needle,
                |data| needle == 4 && data.windows(4).any(|s| s == b"leak"),
            )
            .unwrap()
            .err()
    };
    assert_eq!(refuse(len, 1 << 20, 4), Some(PackRefusal::Leak));
    assert_eq!(
        refuse(len, 1 << 20, usize::MAX),
        Some(PackRefusal::Unusable)
    );
    assert_eq!(refuse(len - 1, 1 << 20, 0), Some(PackRefusal::Unusable));
    assert_eq!(
        refuse(RAW_LIMIT + 1, 1 << 20, 0),
        Some(PackRefusal::TooLarge)
    );
    let capped = store.stage_pack(
        CRATE,
        SESSION,
        &[(FILE.into(), src.clone(), len)],
        (1, PackFormat::Forced(true)),
        0,
        |_| false,
    );
    assert!(capped.is_err_and(|e| e.kind() == io::ErrorKind::FileTooLarge));
    let _gc = store.incr_lock(true, true).unwrap().unwrap();
    let staged = f.stage(&src, true);
    assert!(
        !store
            .write_incremental_pack(&"1".repeat(64), &f.k2, staged)
            .unwrap()
    );
    assert_eq!(store.incr_pack_entries().count(), 0);
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);
}

#[test]
fn both_collectors_charge_shared_blocks_once_and_keep_live_references() {
    for full in [false, true] {
        let f = Fixture::new("chunk-gc");
        let store = &f.store;
        let a = "a".repeat(64);
        let b = "b".repeat(64);
        let mut bytes = incompressible_bytes(2 * BLOCK, 19);
        for key in [&a, &b] {
            put_bytes_unit(store, key, &f.k2, "demo", b"compiled");
            bytes[0] ^= if key == &a { 1 } else { 2 };
            f.publish(key, &bytes, true);
        }
        let newest = store.read_incremental(&b, &f.k2).unwrap();
        let IncrementalPayload::V3(pack, _) = &newest.payload else {
            panic!()
        };
        assert_eq!(store.incr_pack_entries().count(), 4);
        let disk = store.status().incr_bytes;
        assert!(disk < pack.compressed_bytes * 2);
        fs::File::options()
            .write(true)
            .open(store.incr_path(&a, &f.k2))
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        let sweep = |budget| {
            if full {
                store
                    .gc_with_incr_budget(
                        &GcOpts {
                            older_than: None,
                            max_bytes: None,
                            all: false,
                        },
                        budget,
                    )
                    .unwrap();
            } else {
                let report = store.gc_incremental(budget).unwrap().unwrap();
                assert_eq!(report.bytes_left, store.status().incr_bytes);
            }
        };
        sweep(disk);
        assert_eq!(store.status().incr_sessions, 2);
        sweep(disk - 1);
        assert!(store.read_incremental(&a, &f.k2).is_none());
        assert_eq!(store.status().incr_bytes, pack.compressed_bytes);
        assert!(
            store
                .restore_incremental_session(&newest, &f.dir.join("out"))
                .unwrap()
        );
        sweep(0);
        assert_eq!(store.incr_pack_entries().count(), 0);
        assert_eq!(store.status().units, 2);
    }
}

#[test]
fn concurrent_publish_and_restore_see_complete_sessions() {
    let f = Fixture::new("chunk-race");
    let src = f.dir.join("input");
    let bytes = incompressible_bytes(2 * BLOCK, 71);
    fs::write(&src, &bytes).unwrap();
    let key = "a".repeat(64);
    // Race on both missing blocks and an existing, truncated one.
    let broken = path(&f.store, &hash::hex_of(&bytes[BLOCK..]));
    f.store.write_file(&broken, b"truncated").unwrap();
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for i in 0..4 {
            let (f, src, bytes, key, barrier) = (&f, &src, &bytes, &key, &barrier);
            scope.spawn(move || {
                let staged = f.stage(src, true);
                barrier.wait();
                assert!(f.store.write_incremental_pack(key, &f.k2, staged).unwrap());
                let session = f.store.read_incremental(key, &f.k2).unwrap();
                let dst = f.dir.join(i.to_string());
                assert!(f.store.restore_incremental_session(&session, &dst).unwrap());
                assert_eq!(
                    &fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
                    bytes
                );
            });
        }
    });
    assert_eq!(f.store.incr_pack_entries().count(), 3);
    assert_eq!(fs::read_dir(f.store.root.join("tmp")).unwrap().count(), 0);
}

#[test]
#[ignore = "writes and verifies a 257 MiB synthetic file"]
fn above_solid_cap() {
    let f = Fixture::new("chunk-large");
    let src = f.dir.join("input");
    let size = 257 << 20;
    fs::File::create(&src).unwrap().set_len(size).unwrap();
    let input = [(FILE.into(), src.clone(), size)];
    assert_eq!(
        f.store
            .stage_pack(
                CRATE,
                SESSION,
                &input,
                (16 << 20, PackFormat::Forced(false)),
                0,
                |_| false
            )
            .unwrap()
            .err(),
        Some(PackRefusal::TooLarge)
    );
    let key = "a".repeat(64);
    let stage = || {
        f.store
            .stage_incremental_pack(&key, CRATE, SESSION, &input, 16 << 20, 0, |_| false)
            .unwrap()
            .unwrap()
    };
    let blocked = stage();
    let shard = block_shard(&f, &blocked);
    assert!(
        f.store
            .write_incremental_pack(&key, &f.k2, blocked)
            .is_err()
    );
    assert!(f.store.read_incremental(&key, &f.k2).is_none());
    fs::remove_file(shard).unwrap();
    assert!(
        f.store
            .write_incremental_pack(&key, &f.k2, stage())
            .unwrap()
    );
    let session = f.store.read_incremental(&key, &f.k2).unwrap();
    assert_eq!(f.store.incr_pack_entries().count(), 2);
    let dst = f.dir.join("out");
    let now = Instant::now();
    assert!(f.store.restore_incremental_session(&session, &dst).unwrap());
    let elapsed = now.elapsed();
    let restored = dst.join(CRATE).join(SESSION).join(FILE);
    assert_eq!(restored.metadata().unwrap().len(), size);
    let digest = |file: &Path| {
        blake3::Hasher::new()
            .update_reader(fs::File::open(file).unwrap())
            .unwrap()
            .finalize()
    };
    assert_eq!(digest(&src), digest(&restored));
    eprintln!(
        "257 MiB, {} payload bytes, restore {elapsed:?}",
        f.store.status().incr_bytes
    );
}

#[test]
#[ignore = "synthetic storage and warm filesystem restore comparison"]
fn measure_chunk_reuse() {
    let mut totals = Vec::new();
    for chunked in [false, true] {
        let f = Fixture::new("chunk-measure");
        let mut bytes = incompressible_bytes(8 * BLOCK, 42);
        let mut times = Vec::new();
        for revision in 0..8 {
            bytes[revision * BLOCK] ^= 1;
            let key = format!("{revision:064x}");
            let session = f.publish(&key, &bytes, chunked);
            for _ in 0..3 {
                let dst = f.dir.join("out");
                let now = Instant::now();
                assert!(f.store.restore_incremental_session(&session, &dst).unwrap());
                times.push(now.elapsed());
                assert_eq!(
                    fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
                    bytes
                );
                fs::remove_dir_all(dst).unwrap();
            }
        }
        times.sort_unstable();
        let mid = times.len() / 2;
        let median = (times[mid - 1] + times[mid]) / 2;
        let status = f.store.status();
        let total = status.incr_bytes + status.manifest_bytes;
        totals.push(total);
        eprintln!(
            "chunked={chunked} payload={} records={} total={total} median_restore={:?}",
            status.incr_bytes, status.manifest_bytes, median
        );
    }
    assert!(totals[1] < totals[0] / 3);
}

#[test]
fn same_stream_digest_distinct_objects_and_global_budget() {
    // When the whole stream fits in a block its ID equals the V2 pack ID.
    // The GC must still account for both independent physical objects.
    let f = Fixture::new("chunk-mixed");
    let store = &f.store;
    let a = "a".repeat(64);
    let b = "b".repeat(64);
    let data = incompressible_bytes(64 << 10, 87);
    for key in [&a, &b] {
        put_bytes_unit(store, key, &f.k2, "demo", b"compiled");
    }
    let solid = f.publish(&a, &data, false);
    let chunks = f.publish(&b, &data, true);
    let IncrementalPayload::V3(pack, ids) = &chunks.payload else {
        panic!()
    };
    assert_eq!(solid.pack_sha(), Some(pack.sha.as_str()));
    assert_eq!(ids.as_slice(), std::slice::from_ref(&pack.sha));
    assert!(store.verify(true).problems.is_empty());
    assert_eq!(store.incr_pack_entries().count(), 2);
    fs::File::options()
        .write(true)
        .open(store.incr_path(&a, &f.k2))
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(60))
        .unwrap();
    let report = store
        .gc(&GcOpts {
            older_than: None,
            max_bytes: Some(pack.compressed_bytes + 8192),
            all: false,
        })
        .unwrap();
    assert_eq!(report.units_removed, 0);
    assert!(store.read_incremental(&a, &f.k2).is_none());
    assert_eq!(store.status().incr_bytes, pack.compressed_bytes);
    assert!(
        store
            .restore_incremental_session(&chunks, &f.dir.join("out"))
            .unwrap()
    );
}

#[test]
fn changing_an_earlier_file_does_not_shift_large_payloads() {
    let f = Fixture::new("chunk-alignment");
    let large = f.dir.join("large");
    let small = f.dir.join("small");
    let block = incompressible_bytes(BLOCK, 22);
    fs::write(&large, block.repeat(2)).unwrap();
    for n in [0, 127] {
        fs::write(&small, vec![7; n]).unwrap();
        let files = [
            (FILE.into(), large.clone(), 2 * BLOCK as u64),
            ("a".into(), small.clone(), n as u64),
        ];
        let staged = f
            .store
            .stage_pack(
                CRATE,
                SESSION,
                &files,
                (16 << 20, PackFormat::Forced(true)),
                0,
                |_| false,
            )
            .unwrap()
            .unwrap();
        assert!(
            f.store
                .write_incremental_pack(&format!("{n:064x}"), &f.k2, staged)
                .unwrap()
        );
    }
    // Two different prefixes and one payload referenced four times.
    assert_eq!(f.store.incr_pack_entries().count(), 3);
    let shared = path(&f.store, &hash::hex_of(&block));
    assert!(shared.is_file());
    fs::remove_file(shared).unwrap();
    let gc = f
        .store
        .gc_incremental(DEFAULT_INCR_MAX_BYTES)
        .unwrap()
        .unwrap();
    assert_eq!(gc.sessions_removed, 2);
    assert_eq!(gc.packs_removed, 2);
    assert_eq!(gc.bytes_left, 0);
}

#[test]
fn automatic_selection_seeds_shares_and_returns_to_solid() {
    let f = Fixture::new("chunk-auto");
    let store = &f.store;
    let key = "a".repeat(64);
    let src = f.dir.join("input");
    let publish = |rev: u8, data: &[u8]| {
        fs::write(&src, data).unwrap();
        let k2 = format!("{rev:064x}");
        let files = [(FILE.into(), src.clone(), data.len() as u64)];
        let staged = store
            .stage_incremental_pack(&key, CRATE, SESSION, &files, 16 << 20, 0, |_| false)
            .unwrap()
            .unwrap();
        assert!(store.write_incremental_pack(&key, &k2, staged).unwrap());
        let session = store.read_incremental(&key, &k2).unwrap();
        let dst = f.dir.join(rev.to_string());
        assert!(store.restore_incremental_session(&session, &dst).unwrap());
        assert_eq!(
            fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
            data
        );
        session.payload
    };
    let mut data = incompressible_bytes(8 * BLOCK, 93);
    assert!(matches!(
        publish(0, &data[..BLOCK]),
        IncrementalPayload::V2(_)
    ));
    assert!(matches!(publish(1, &data), IncrementalPayload::V3(..)));
    let before = store.status().incr_bytes;
    data[0] ^= 1;
    assert!(matches!(publish(2, &data), IncrementalPayload::V3(..)));
    assert!(store.status().incr_bytes - before < 2 * BLOCK as u64);
    data.rotate_right(1);
    assert!(matches!(publish(3, &data), IncrementalPayload::V2(_)));
    assert!(matches!(
        publish(4, &incompressible_bytes(8 * BLOCK, 94)),
        IncrementalPayload::V2(_)
    ));
    data.rotate_left(1);
    assert!(matches!(publish(5, &data), IncrementalPayload::V3(..)));
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);
}

// Make a particular chunk shard unusable *after* successful staging.
// A probe alone cannot guarantee publication will work.
fn block_shard(f: &Fixture, staged: &StagedIncrementalPack) -> PathBuf {
    let StagedData::Chunked(data) = &staged.data else {
        panic!()
    };
    let id = data
        .order
        .iter()
        .find(|id| id[..2] != staged.pack.sha[..2])
        .unwrap();
    let shard = path(&f.store, id).parent().unwrap().to_owned();
    fs::create_dir_all(shard.parent().unwrap()).unwrap();
    fs::write(&shard, b"blocked").unwrap();
    shard
}

#[test]
fn late_link_failure_uses_scanned_bytes_and_rechecks_solid_budget() {
    let f = Fixture::new("chunk-fallback");
    let key = "a".repeat(64);
    let src = f.dir.join("input");
    let data = incompressible_bytes(BLOCK, 20).repeat(4);
    fs::write(&src, &data).unwrap();
    let files = [(FILE.into(), src.clone(), data.len() as u64)];
    let stage = |limit| {
        f.store
            .stage_incremental_pack(&key, CRATE, SESSION, &files, limit, 0, |_| false)
            .unwrap()
            .unwrap()
    };
    let capped = stage(2 << 20);
    let staged = stage(16 << 20);
    let shard = block_shard(&f, &staged);
    fs::write(src, b"changed after leak scan").unwrap();
    assert!(
        f.store
            .write_incremental_pack(&key, &f.k2, capped)
            .is_err_and(|e| e.kind() == io::ErrorKind::FileTooLarge)
    );
    assert!(f.store.read_incremental(&key, &f.k2).is_none());
    assert!(f.store.write_incremental_pack(&key, &f.k2, staged).unwrap());
    fs::remove_file(shard).unwrap();
    let session = f.store.read_incremental(&key, &f.k2).unwrap();
    assert!(matches!(session.payload, IncrementalPayload::V2(_)));
    let dst = f.dir.join("out");
    assert!(f.store.restore_incremental_session(&session, &dst).unwrap());
    assert_eq!(
        fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
        data
    );
    f.store
        .gc_incremental(DEFAULT_INCR_MAX_BYTES)
        .unwrap()
        .unwrap();
    assert_eq!(f.store.incr_pack_entries().count(), 1);
    assert_eq!(fs::read_dir(f.store.root.join("tmp")).unwrap().count(), 0);
}

#[test]
fn automatic_publish_repairs_shared_damage_and_preserves_older_sessions() {
    let f = Fixture::new("chunk-repair");
    let store = &f.store;
    let key = "a".repeat(64);
    let src = f.dir.join("input");
    let mut bytes = incompressible_bytes(4 * BLOCK, 73);
    let shared = path(store, &hash::hex_of(&bytes[3 * BLOCK..]));
    let mut restored = 0;
    for rev in 0..=8u8 {
        let k2 = format!("{rev:064x}");
        put_bytes_unit(store, &key, &k2, "demo", b"compiled");
        bytes[0] = rev;
        fs::write(&src, &bytes).unwrap();
        let files = [(FILE.into(), src.clone(), bytes.len() as u64)];
        let staged = store
            .stage_incremental_pack(&key, CRATE, SESSION, &files, 16 << 20, 0, |_| false)
            .unwrap()
            .unwrap();
        assert!(matches!(staged.data, StagedData::Chunked(_)));
        let written = store.write_incremental_pack(&key, &k2, staged);
        store
            .gc_incremental(DEFAULT_INCR_MAX_BYTES)
            .unwrap()
            .unwrap();
        store
            .gc(&GcOpts {
                older_than: None,
                max_bytes: None,
                all: false,
            })
            .unwrap();
        if written.is_ok_and(|ok| ok) {
            let session = store.read_incremental(&key, &k2).unwrap();
            assert!(matches!(session.payload, IncrementalPayload::V3(..)));
            let dst = f.dir.join(format!("out-{rev}"));
            assert!(store.restore_incremental_session(&session, &dst).unwrap());
            assert_eq!(
                fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
                bytes
            );
            restored += u8::from(rev != 0);
        }
        if rev == 0 {
            fs::write(&shared, []).unwrap();
        }
    }
    assert_eq!(restored, 8, "later revisions stored and restored");
    let original = store.read_incremental(&key, &"0".repeat(64)).unwrap();
    let dst = f.dir.join("original");
    assert!(store.restore_incremental_session(&original, &dst).unwrap());
    bytes[0] = 0;
    assert_eq!(
        fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap(),
        bytes
    );
    assert!(store.verify(true).problems.is_empty());
}

#[test]
fn repair_needs_verified_staged_bytes_and_leaves_valid_blocks_alone() {
    let f = Fixture::new("repair-validation");
    let store = &f.store;
    let key = "a".repeat(64);
    let next = "b".repeat(64);
    let data = incompressible_bytes(2 * BLOCK, 13);
    let session = f.publish(&key, &data, true);
    let id = hash::hex_of(&data[BLOCK..]);
    let dest = path(store, &id);
    let original = fs::read(&dest).unwrap();
    let src = f.dir.join("input");
    let stage = || f.stage(&src, true);
    let bad = stage();
    let StagedData::Chunked(temp) = &bad.data else {
        panic!()
    };
    fs::write(
        &temp.files[&id].path,
        zstd::bulk::compress(b"wrong content", 1).unwrap(),
    )
    .unwrap();
    fs::write(&dest, b"broken").unwrap();
    assert!(store.write_incremental_pack(&key, &next, bad).is_err());
    assert_eq!(fs::read(&dest).unwrap(), b"broken");
    assert!(store.read_incremental(&key, &next).is_none());
    for corrupt in [
        original[..original.len() / 2].to_vec(),
        zstd::bulk::compress(b"wrong content", 1).unwrap(),
        vec![0; MAX_ENCODED as usize + 1],
    ] {
        fs::write(&dest, &corrupt).unwrap();
        let other = f.dir.join("old-inode");
        fs::hard_link(&dest, &other).unwrap();
        assert!(store.write_incremental_pack(&key, &next, stage()).unwrap());
        assert_eq!(fs::read(&other).unwrap(), corrupt);
        fs::remove_file(other).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), original);
    }
    let identity = FileIdentity::from_path(&dest);
    assert!(store.write_incremental_pack(&key, &next, stage()).unwrap());
    assert_eq!(FileIdentity::from_path(&dest), identity);
    assert!(
        store
            .restore_incremental_session(&session, &f.dir.join("restored"))
            .unwrap()
    );
}

#[cfg(unix)]
#[test]
fn publication_does_not_replace_links_or_unreadable_blocks() {
    let f = Fixture::new("repair-io");
    let store = &f.store;
    let key = "a".repeat(64);
    let next = "b".repeat(64);
    let data = incompressible_bytes(BLOCK, 77);
    put_bytes_unit(store, &key, &f.k2, "demo", b"compiled");
    f.publish(&key, &data, true);
    let dest = path(store, &hash::hex_of(&data));
    let publish = || store.write_incremental_pack(&key, &next, f.stage(&f.dir.join("input"), true));
    if !running_as_root() {
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o000)).unwrap();
        assert!(publish().is_err_and(|e| e.kind() == io::ErrorKind::PermissionDenied));
        let report = store.verify(false);
        assert_eq!(report.quarantined, 0, "{report:?}");
        assert!(report.not_moved > 0);
        assert!(store.read_incremental(&key, &f.k2).is_some());
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let other = f.dir.join("other");
    fs::rename(&dest, &other).unwrap();
    std::os::unix::fs::symlink(&other, &dest).unwrap();
    assert!(publish().is_err());
    assert!(dest.is_symlink());
    assert!(store.read_incremental(&key, &next).is_none());
    assert_eq!(read_block(&other, &hash::hex_of(&data)).unwrap().0, data);
}

#[test]
fn inventory_tolerates_a_collected_entry_but_live_records_need_every_block() {
    let f = Fixture::new("repair-audit");
    let store = &f.store;
    let key = "a".repeat(64);
    put_bytes_unit(store, &key, &f.k2, "demo", b"compiled");
    let session = f.publish(&key, b"synthetic", true);
    let IncrementalPayload::V3(_, ids) = &session.payload else {
        panic!()
    };
    let entry = store.incr_pack_entries().next().unwrap();
    // Interleave inventory, collection and verification deterministically.
    store.gc_incremental(0).unwrap().unwrap();
    assert!(!entry.path().exists());
    audit_entry(&entry, &ids[0]).unwrap();
    store.write_incremental(&key, &f.k2, &session).unwrap();
    let audit = store.verify(true);
    assert_eq!(audit.problems.len(), 1, "{audit:?}");
    assert!(audit.problems[0].contains("missing or damaged incremental chunks"));
}
