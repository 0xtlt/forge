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

    // One session per revision under the same K1. Staging must select V3.
    fn publish_auto(&self, rev: u8, data: &[u8]) -> io::Result<bool> {
        let (k1, k2) = Self::auto_key(rev);
        put_bytes_unit(&self.store, &k1, &k2, "demo", b"compiled");
        let src = self.dir.join("input");
        fs::write(&src, data).unwrap();
        let files = [(FILE.into(), src, data.len() as u64)];
        let staged = self
            .store
            .stage_incremental_pack(&k1, CRATE, SESSION, &files, 16 << 20, 0, |_| false)?
            .unwrap();
        assert!(matches!(staged.data, StagedData::Chunked(_)));
        self.store.write_incremental_pack(&k1, &k2, staged)
    }

    fn auto_key(rev: u8) -> (String, String) {
        ("a".repeat(64), format!("{rev:064x}"))
    }

    fn read_auto(&self, rev: u8) -> Option<IncrementalSession> {
        let (k1, k2) = Self::auto_key(rev);
        self.store.read_incremental(&k1, &k2)
    }

    fn assert_restores(&self, session: &IncrementalSession, data: &[u8]) {
        let dst = self.dir.join("restored");
        assert!(
            self.store
                .restore_incremental_session(session, &dst)
                .unwrap()
        );
        assert!(fs::read(dst.join(CRATE).join(SESSION).join(FILE)).unwrap() == data);
        fs::remove_dir_all(dst).unwrap();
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
        meta.raw_bytes += 1;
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
fn far_oversized_sessions_are_refused_before_encoding() {
    let f = Fixture::new("chunk-projection");
    let src = f.dir.join("input");
    let limit = 16 << 20;
    let key = "a".repeat(64);
    // The refusal and how many bytes the encoder scanned before it.
    let stage = |size: u64| {
        let scanned = std::cell::Cell::new(0);
        let files = [(FILE.into(), src.clone(), size)];
        let staged = f
            .store
            .stage_incremental_pack(&key, CRATE, SESSION, &files, limit, 0, |data| {
                scanned.set(scanned.get() + data.len());
                false
            })
            .unwrap();
        (staged, scanned.get())
    };
    let random = incompressible_bytes(40 * BLOCK, 11);
    let size = random.len() as u64;
    let mixed = |blocks: usize| {
        // Spread the incompressible blocks over the file.
        let mut data = vec![0; random.len()];
        for i in 0..blocks {
            let at = i * 40 / blocks * BLOCK;
            data[at..at + BLOCK].copy_from_slice(&random[at..at + BLOCK]);
        }
        data
    };

    // Far over the limit, whether or not everything is incompressible.
    for data in [random.clone(), mixed(24)] {
        fs::write(&src, &data).unwrap();
        let (staged, scanned) = stage(size);
        assert_eq!(staged.err(), Some(PackRefusal::TooLarge));
        assert_eq!(scanned, 0);
    }
    assert!(fs::read_dir(f.store.root.join("tmp")).map_or(true, |mut d| d.next().is_none()));

    // Under the limit: mostly zeros, then few blocks repeated many times.
    for data in [mixed(12), mixed(1), random[..5 * BLOCK].repeat(8)] {
        fs::write(&src, &data).unwrap();
        let (staged, scanned) = stage(size);
        assert_eq!(scanned, data.len());
        assert!(
            f.store
                .write_incremental_pack(&key, &f.k2, staged.ok().unwrap())
                .unwrap()
        );
        f.assert_restores(&f.store.read_incremental(&key, &f.k2).unwrap(), &data);
    }

    // Slightly over: the encoder decides, and still enforces the limit.
    fs::write(&src, mixed(16)).unwrap();
    let (staged, scanned) = stage(size);
    assert_eq!(staged.err(), Some(PackRefusal::TooLarge));
    assert!(scanned > 0);
    // So does it for a session that shrank or disappeared.
    fs::write(&src, &random[..BLOCK]).unwrap();
    assert_eq!(stage(size).0.err(), Some(PackRefusal::Unusable));
    fs::remove_file(&src).unwrap();
    assert_eq!(stage(size).0.err(), Some(PackRefusal::Unusable));
    assert_eq!(fs::read_dir(f.store.root.join("tmp")).unwrap().count(), 0);
}

#[test]
fn a_session_that_fits_is_encoded_despite_a_high_projection() {
    let f = Fixture::new("projection-margin");
    // Each part of a block is mostly zeros. The rest starts with a run found
    // in all parts of the block, and no single probe sees it twice. So the
    // projection is about 10% too high, like the worst on real sessions.
    let mut data = incompressible_bytes(40 * BLOCK, 13);
    for block in data.chunks_mut(BLOCK) {
        let run = block[..2600].to_vec();
        for part in block.chunks_mut(PROBE) {
            part[..run.len()].copy_from_slice(&run);
            part[24 << 10..].fill(0);
        }
    }
    let src = f.dir.join("session");
    fs::write(&src, &data).unwrap();
    let raw = data.len() as u64;
    let files = [(FILE.to_string(), src.clone(), raw)];
    let projected = project(&[(FILE, src.as_path(), raw)], raw)
        .unwrap()
        .unwrap();
    let key = "a".repeat(64);
    // Whether it would share blocks, or the refusal. Then the bytes encoded.
    let stage = |limit| {
        let scanned = std::cell::Cell::new(0);
        let staged = f
            .store
            .stage_incremental_pack(&key, CRATE, SESSION, &files, limit, 0, |bytes| {
                scanned.set(scanned.get() + bytes.len() as u64);
                false
            })
            .unwrap();
        let kind = staged.map(|s| matches!(s.data, StagedData::Chunked(_)));
        (kind, scanned.get())
    };
    // Shared blocks first. A seed without common blocks then selects V2.
    for chunked in [true, false] {
        if !chunked {
            f.publish(&key, &incompressible_bytes(4 * BLOCK, 14), true);
        }
        let unlimited = (u64::MAX, PackFormat::Forced(chunked));
        let exact = f
            .store
            .stage_pack(CRATE, SESSION, &files, unlimited, 0, |_| false)
            .unwrap()
            .unwrap()
            .pack
            .compressed_bytes;
        assert!(
            (108..112).contains(&(projected * 100 / exact)),
            "{projected} {exact}"
        );
        assert!(raw > 2 * exact, "too small to be probed");
        // It just fits, whatever the projection says.
        assert_eq!(stage(exact), (Ok(chunked), raw));
        // One byte less, and the encoder still enforces the limit.
        let (refused, encoded) = stage(exact - 1);
        assert_eq!(refused, Err(PackRefusal::TooLarge));
        assert!(encoded > 0);
        // A session clearly over the limit costs no encoding.
        assert_eq!(stage(exact * 4 / 5), (Err(PackRefusal::TooLarge), 0));
    }
}

#[test]
fn projection_reads_small_files_as_one_stream() {
    let f = Fixture::new("projection-small");
    let data = incompressible_bytes(40 * BLOCK, 12);
    let mut paths = Vec::new();
    // Many files smaller than one probe, some of them empty.
    for (i, part) in data.chunks(20_011).enumerate() {
        let path = f.dir.join(format!("{i:05}"));
        fs::write(&path, if i % 2 == 0 { part } else { &[] }).unwrap();
        paths.push(path);
    }
    let files: Vec<_> = paths
        .iter()
        .map(|p| ("", p.as_path(), p.metadata().unwrap().len()))
        .collect();
    let raw: u64 = files.iter().map(|f| f.2).sum();
    let projected = project(&files, raw).unwrap().unwrap();
    assert!(projected.abs_diff(raw) < raw / 50, "{projected} {raw}");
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
    // Too large for a solid pack, so an unusable block means no session.
    let zeros = path(&f.store, &hash::hex_of(&vec![0; BLOCK]));
    let _ = fs::remove_file(&zeros);
    fs::create_dir_all(&zeros).unwrap();
    assert!(
        f.store
            .write_incremental_pack(&key, &f.k2, stage())
            .is_err()
    );
    assert!(f.store.read_incremental(&key, &f.k2).is_none());
    fs::remove_dir(zeros).unwrap();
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
    // Corrupt the on-disk block before staging so the encoder stages a fresh
    // replacement temp file, then tamper with that temp file before publish.
    fs::write(&dest, b"broken").unwrap();
    let bad = stage();
    let StagedData::Chunked(temp) = &bad.data else {
        panic!()
    };
    let StagedBlock::Staged(tmp) = &temp.blocks[&id] else {
        panic!("damaged on-disk block must be staged as a temp file")
    };
    fs::write(
        &tmp.path,
        zstd::bulk::compress(b"wrong content", 1).unwrap(),
    )
    .unwrap();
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

#[test]
fn repairs_with_another_encoded_length_keep_older_sessions() {
    // Text whose encoded length depends on the level, in both directions.
    let block = |seed: usize| -> Vec<u8> {
        (0..BLOCK)
            .map(|i| b"the quick brown fox jumps"[(i * i / 7 + i / 90 + seed) % 25])
            .collect()
    };
    for level in [19, -7] {
        let f = Fixture::new("repair-length");
        let store = &f.store;
        let revision = |rev: u8| [block(usize::from(rev)), block(7), block(9)].concat();
        let old = revision(0);
        for raw in old.chunks(BLOCK) {
            let frame = zstd::bulk::compress(raw, level).unwrap();
            store
                .write_file(&path(store, &hash::hex_of(raw)), &frame)
                .unwrap();
        }
        let publish = |rev: u8| {
            let key = format!("{rev:064x}");
            put_bytes_unit(store, &key, &f.k2, "demo", b"compiled");
            f.publish(&key, &revision(rev), true)
        };
        let first = publish(0);
        let shared = path(store, &hash::hex_of(&old[BLOCK..2 * BLOCK]));
        let before = shared.metadata().unwrap().len();
        fs::write(&shared, []).unwrap();
        f.assert_cold(&first);
        let second = publish(1);
        let after = shared.metadata().unwrap().len();
        assert!(if level > 1 {
            after > before
        } else {
            after < before
        });

        f.assert_restores(&first, &old);
        f.assert_restores(&second, &revision(1));
        assert!(store.verify(true).problems.is_empty());

        // The new record and both collectors use the current lengths.
        let IncrementalPayload::V3(pack, ids) = &second.payload else {
            panic!()
        };
        let len = |id: &String| path(store, id).metadata().unwrap().len();
        let distinct: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(
            pack.compressed_bytes,
            distinct.into_iter().map(len).sum::<u64>()
        );
        let disk = store.status().incr_bytes;
        let report = store.gc_incremental(disk).unwrap().unwrap();
        assert_eq!((report.sessions_kept, report.bytes_left), (2, disk));
        let report = store.gc_incremental(disk - 1).unwrap().unwrap();
        assert!(report.sessions_removed > 0);
        assert_eq!(report.bytes_left, store.status().incr_bytes);
    }
}

#[test]
fn reads_stop_at_the_compressed_budget_whatever_the_record_says() {
    let f = Fixture::new("read-budget");
    let data = incompressible_bytes(2 * BLOCK, 5);
    let session = f.publish(&"a".repeat(64), &[&data[..], &data[..]].concat(), true);
    let IncrementalPayload::V3(pack, ids) = &session.payload else {
        panic!()
    };
    // Each distinct block is charged once, at its length on disk.
    let read = |budget| {
        let mut reader = Reader::new(&f.store, ids, budget);
        io::copy(&mut reader, &mut io::sink())
    };
    assert!(read(pack.compressed_bytes).unwrap() > 4 * BLOCK as u64);
    assert!(read(pack.compressed_bytes - 1).is_err_and(|e| e.kind() == io::ErrorKind::InvalidData));
}

#[test]
fn sampling_selects_shared_blocks_whatever_their_damage() {
    for damage in [
        vec![],
        b"x".to_vec(),
        incompressible_bytes(BLOCK, 3),
        vec![0; MAX_ENCODED as usize + 1],
    ] {
        let f = Fixture::new("sample-damage");
        let old = incompressible_bytes(8 * BLOCK, 31);
        assert!(f.publish_auto(0, &old).unwrap());
        for raw in old[BLOCK..].chunks(BLOCK) {
            fs::write(path(&f.store, &hash::hex_of(raw)), &damage).unwrap();
        }
        let mut new = old.clone();
        new[0] ^= 1;
        assert!(f.publish_auto(1, &new).unwrap());
        let session = f.read_auto(1).unwrap();
        assert!(matches!(session.payload, IncrementalPayload::V3(..)));
        f.assert_restores(&session, &new);
        f.assert_restores(&f.read_auto(0).unwrap(), &old);
        assert!(f.store.verify(true).problems.is_empty());
    }
}

// Never replace what cannot be read, and still store the session.
#[cfg(unix)]
#[test]
fn unusable_blocks_fall_back_to_solid_packs_and_stay_untouched() {
    for kind in ["unreadable", "link", "directory"] {
        if kind == "unreadable" && running_as_root() {
            continue;
        }
        let f = Fixture::new("repair-unusable");
        let store = &f.store;
        let mut data = incompressible_bytes(8 * BLOCK, 77);
        assert!(f.publish_auto(0, &data).unwrap());
        // The sampler looks at blocks 2 and 6. It misses this one, so only
        // publication can find out.
        let dest = path(store, &hash::hex_of(&data[4 * BLOCK..5 * BLOCK]));
        let good = fs::read(&dest).unwrap();
        let other = f.dir.join("other");
        match kind {
            "unreadable" => fs::set_permissions(&dest, fs::Permissions::from_mode(0o000)).unwrap(),
            _ => {
                fs::rename(&dest, &other).unwrap();
                if kind == "link" {
                    std::os::unix::fs::symlink(&other, &dest).unwrap();
                } else {
                    fs::create_dir(&dest).unwrap();
                }
            }
        }
        let identity = |p: &Path| {
            use std::os::unix::fs::MetadataExt;
            let m = fs::symlink_metadata(p).unwrap();
            (m.ino(), m.mode(), m.len(), m.mtime_nsec())
        };
        let before = identity(&dest);
        let first = f.read_auto(0).unwrap();
        f.assert_cold(&first);
        for rev in 1..=5 {
            data[0] = data[0].wrapping_add(1);
            // An identical direct pack must work with the fallback's.
            let solid = (rev == 1).then(|| {
                let key = "b".repeat(64);
                put_bytes_unit(store, &key, &f.k2, "demo", b"compiled");
                f.publish(&key, &data, false)
            });
            assert!(f.publish_auto(rev, &data).unwrap(), "{kind} {rev}");
            let session = f.read_auto(rev).unwrap();
            assert!(matches!(session.payload, IncrementalPayload::V2(_)));
            f.assert_restores(&session, &data);
            if let Some(solid) = solid {
                f.assert_restores(&solid, &data);
            }
            assert_eq!(identity(&dest), before, "{kind} {rev}");
        }
        assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);
        match kind {
            "unreadable" => {
                let report = store.verify(false);
                assert_eq!(report.quarantined, 0, "{report:?}");
                assert!(report.not_moved > 0);
                fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
            }
            "link" => {
                fs::remove_file(&dest).unwrap();
                fs::rename(&other, &dest).unwrap();
            }
            _ => {
                fs::remove_dir(&dest).unwrap();
                fs::rename(&other, &dest).unwrap();
            }
        }
        // Usable again. The older session comes back and sharing resumes.
        assert_eq!(fs::read(&dest).unwrap(), good);
        data[0] = data[0].wrapping_sub(5);
        f.assert_restores(&first, &data);
        data[0] = data[0].wrapping_add(6);
        assert!(f.publish_auto(6, &data).unwrap());
        assert!(matches!(
            f.read_auto(6).unwrap().payload,
            IncrementalPayload::V3(..)
        ));
    }
}

#[test]
fn transient_failures_skip_one_session_without_a_fallback() {
    let f = Fixture::new("repair-transient");
    let store = &f.store;
    let mut data = incompressible_bytes(4 * BLOCK, 57);
    assert!(f.publish_auto(0, &data).unwrap());
    let dest = path(store, &hash::hex_of(&data[3 * BLOCK..]));
    fs::write(&dest, b"broken").unwrap();
    data[0] ^= 1;
    let busy = store.open_control_file("incr-repair.lock").unwrap();
    busy.lock().unwrap();
    assert!(
        f.publish_auto(1, &data)
            .is_err_and(|e| e.kind() == io::ErrorKind::WouldBlock)
    );
    assert_eq!(fs::read(&dest).unwrap(), b"broken");
    assert!(f.read_auto(1).is_none());
    busy.unlock().unwrap();
    assert!(f.publish_auto(1, &data).unwrap());
    let session = f.read_auto(1).unwrap();
    assert!(matches!(session.payload, IncrementalPayload::V3(..)));
    f.assert_restores(&session, &data);

    let persists = |e: io::Error| may_persist(&dest, &e);
    assert!(persists(io::ErrorKind::PermissionDenied.into()));
    for kind in [
        io::ErrorKind::WouldBlock,
        io::ErrorKind::Interrupted,
        io::ErrorKind::StorageFull,
        io::ErrorKind::OutOfMemory,
        io::ErrorKind::InvalidData,
        io::ErrorKind::Other,
    ] {
        assert!(!persists(kind.into()), "{kind:?}");
    }
    #[cfg(unix)]
    {
        assert!(persists(io::Error::from_raw_os_error(libc::EIO)));
        for errno in [libc::EMFILE, libc::ENFILE, libc::ENOMEM, libc::ENOSPC] {
            assert!(!persists(io::Error::from_raw_os_error(errno)), "{errno}");
        }
    }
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

fn take_perf() -> PerfCounts {
    PERF.with(|cell| cell.replace(PerfCounts::default()))
}

#[test]
fn unchanged_chunks_skip_recompression_staging_and_settled_publish_redecode() {
    let f = Fixture::new("chunk-reuse-perf");
    let store = &f.store;
    let src = f.dir.join("input");
    let mut data = incompressible_bytes(6 * BLOCK, 41);
    fs::write(&src, &data).unwrap();

    // 1. Cold staging compresses all distinct blocks (framing + 6 payload blocks)
    // using a single reused Compressor and zero Decompressors.
    let _ = take_perf();
    let cold = f.stage(&src, true);
    let perf = take_perf();
    assert_eq!(perf.compressors_created, 1);
    assert_eq!(perf.blocks_compressed, 7);
    assert_eq!(perf.decompressors_created, 0);
    assert_eq!(perf.blocks_decompressed, 0);
    let StagedData::Chunked(staged_cold) = &cold.data else {
        panic!()
    };
    assert_eq!(
        staged_cold
            .blocks
            .values()
            .filter(|b| matches!(b, StagedBlock::Staged(_)))
            .count(),
        7
    );
    let k0 = format!("{:064x}", 0u8);
    put_bytes_unit(store, &k0, &f.k2, "demo", b"compiled");
    assert!(store.write_incremental_pack(&k0, &f.k2, cold).unwrap());
    let perf = take_perf();
    assert_eq!(perf.decompressors_created, 0);
    assert_eq!(perf.blocks_decompressed, 0);

    // Wait past the filesystem clock tick so stored chunks are settled.
    std::thread::sleep(Duration::from_millis(50));

    // 2. Re-staging identical bytes must allocate zero Compressors, compress
    // zero blocks, create zero temp files, and verify with a single Decompressor.
    let _ = take_perf();
    let warm = f.stage(&src, true);
    let perf = take_perf();
    assert_eq!(perf.compressors_created, 0);
    assert_eq!(perf.blocks_compressed, 0);
    assert_eq!(perf.decompressors_created, 1);
    assert_eq!(perf.blocks_decompressed, 7);
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);
    let StagedData::Chunked(staged_warm) = &warm.data else {
        panic!()
    };
    let all_settled = staged_warm.blocks.values().all(|b| match b {
        StagedBlock::Reused(info) => info.settled_identity.is_some(),
        StagedBlock::Staged(_) => false,
    });
    assert_eq!(
        staged_warm
            .blocks
            .values()
            .filter(|b| matches!(b, StagedBlock::Reused(_)))
            .count(),
        7
    );
    let k1 = format!("{:064x}", 1u8);
    put_bytes_unit(store, &k1, &f.k2, "demo", b"compiled");
    assert!(store.write_incremental_pack(&k1, &f.k2, warm).unwrap());
    let perf = take_perf();
    if all_settled {
        assert_eq!(perf.decompressors_created, 0);
        assert_eq!(perf.blocks_decompressed, 0);
        assert_eq!(perf.publish_reused_fast, 7);
        assert_eq!(perf.publish_reused_reverified, 0);
    }

    // 3. Editing one block only compresses and stages that single block while
    // reusing the other 6 blocks (5 payload + framing).
    data[0] ^= 0x55;
    fs::write(&src, &data).unwrap();
    let _ = take_perf();
    let edited = f.stage(&src, true);
    let perf = take_perf();
    assert_eq!(perf.compressors_created, 1);
    assert_eq!(perf.blocks_compressed, 1);
    assert_eq!(perf.decompressors_created, 1);
    assert_eq!(perf.blocks_decompressed, 6);
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 1);
    let StagedData::Chunked(staged_edited) = &edited.data else {
        panic!()
    };
    let reused_settled = staged_edited
        .blocks
        .values()
        .filter(|b| matches!(b, StagedBlock::Reused(_)))
        .all(|b| matches!(b, StagedBlock::Reused(info) if info.settled_identity.is_some()));
    let k2_key = format!("{:064x}", 2u8);
    put_bytes_unit(store, &k2_key, &f.k2, "demo", b"compiled");
    assert!(store.write_incremental_pack(&k2_key, &f.k2, edited).unwrap());
    let perf = take_perf();
    if reused_settled {
        assert_eq!(perf.decompressors_created, 0);
        assert_eq!(perf.blocks_decompressed, 0);
        assert_eq!(perf.publish_reused_fast, 6);
        assert_eq!(perf.publish_reused_reverified, 0);
    }
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);

    // 4. Multi-block restore reuses a single Decompressor and recovers exact bytes.
    let session = store.read_incremental(&k2_key, &f.k2).unwrap();
    let _ = take_perf();
    f.assert_restores(&session, &data);
    let perf = take_perf();
    assert_eq!(perf.decompressors_created, 1);
    assert_eq!(perf.blocks_decompressed, 7);
    assert_eq!(perf.compressors_created, 0);

    data[0] ^= 0x55;
    f.assert_restores(&store.read_incremental(&k0, &f.k2).unwrap(), &data);
    f.assert_restores(&store.read_incremental(&k1, &f.k2).unwrap(), &data);
    assert!(store.verify(true).problems.is_empty());
}

#[test]
fn reused_chunks_handle_late_deletion_corruption_and_valid_replacement() {
    let f = Fixture::new("chunk-reused-races");
    let store = &f.store;
    let src = f.dir.join("input");
    let block = |seed: usize| -> Vec<u8> {
        (0..BLOCK)
            .map(|i| b"the quick brown fox jumps"[(i * i / 7 + i / 90 + seed) % 25])
            .collect()
    };
    let mut data = [block(1), block(2), block(3), block(4)].concat();
    let k0 = format!("{:064x}", 0u8);
    put_bytes_unit(store, &k0, &f.k2, "demo", b"compiled");
    let s0 = f.publish(&k0, &data, true);
    let b2_raw = block(3);
    let b2_id = hash::hex_of(&b2_raw);
    let b2_path = path(store, &b2_id);
    let b2_orig = fs::read(&b2_path).unwrap();

    // 1. Concurrent deletion of a reused chunk between stage() and publish()
    // aborts before linking any new staged chunks or writing a broken record.
    data[0] ^= 1;
    let b0_new_id = hash::hex_of(&data[..BLOCK]);
    fs::write(&src, &data).unwrap();
    let staged = f.stage(&src, true);
    fs::remove_file(&b2_path).unwrap();
    let k1 = format!("{:064x}", 1u8);
    assert!(
        store
            .write_incremental_pack(&k1, &f.k2, staged)
            .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
    );
    assert!(store.read_incremental(&k1, &f.k2).is_none());
    assert!(
        !path(store, &b0_new_id).exists(),
        "new block should not be linked when a reused block disappeared"
    );
    assert_eq!(fs::read_dir(store.root.join("tmp")).unwrap().count(), 0);

    // Next build sees b2 is missing, stages it fresh, and succeeds.
    put_bytes_unit(store, &k1, &f.k2, "demo", b"compiled");
    assert!(
        store
            .write_incremental_pack(&k1, &f.k2, f.stage(&src, true))
            .unwrap()
    );
    f.assert_restores(&store.read_incremental(&k1, &f.k2).unwrap(), &data);

    // 2. Late in-place same-length corruption on an unsettled reused block is
    // caught during publish (no broken record committed), then repaired next build.
    let k2_key = format!("{:064x}", 2u8);
    let staged_unsettled = f.stage(&src, true);
    let same_len_garbage = vec![0xAB; b2_orig.len()];
    fs::write(&b2_path, &same_len_garbage).unwrap();
    assert!(
        store
            .write_incremental_pack(&k2_key, &f.k2, staged_unsettled)
            .is_err_and(|e| e.kind() == io::ErrorKind::InvalidData)
    );
    assert!(store.read_incremental(&k2_key, &f.k2).is_none());
    assert_eq!(fs::read(&b2_path).unwrap(), same_len_garbage);
    put_bytes_unit(store, &k2_key, &f.k2, "demo", b"compiled");
    assert!(
        store
            .write_incremental_pack(&k2_key, &f.k2, f.stage(&src, true))
            .unwrap()
    );
    assert_eq!(fs::read(&b2_path).unwrap(), b2_orig);

    // 3. Late in-place same-length corruption on a settled reused block is also
    // caught because ctime/ChangeTime changes FileIdentity.
    std::thread::sleep(Duration::from_millis(50));
    let k3 = format!("{:064x}", 3u8);
    let staged_settled = f.stage(&src, true);
    let same_len_garbage2 = vec![0xCD; b2_orig.len()];
    fs::write(&b2_path, &same_len_garbage2).unwrap();
    assert!(
        store
            .write_incremental_pack(&k3, &f.k2, staged_settled)
            .is_err_and(|e| e.kind() == io::ErrorKind::InvalidData)
    );
    assert!(store.read_incremental(&k3, &f.k2).is_none());
    put_bytes_unit(store, &k3, &f.k2, "demo", b"compiled");
    assert!(
        store
            .write_incremental_pack(&k3, &f.k2, f.stage(&src, true))
            .unwrap()
    );
    assert_eq!(fs::read(&b2_path).unwrap(), b2_orig);

    // 4. Late valid replacement with a different zstd level/length is re-verified,
    // accepted, and its new on-disk length is recorded accurately.
    std::thread::sleep(Duration::from_millis(50));
    let k4 = format!("{:064x}", 4u8);
    put_bytes_unit(store, &k4, &f.k2, "demo", b"compiled");
    let staged_replace = f.stage(&src, true);
    let alt_frame = zstd::bulk::compress(&b2_raw, -7).unwrap();
    assert_ne!(alt_frame.len(), b2_orig.len());
    store.write_file(&b2_path, &alt_frame).unwrap();
    assert!(
        store
            .write_incremental_pack(&k4, &f.k2, staged_replace)
            .unwrap()
    );
    let s4 = store.read_incremental(&k4, &f.k2).unwrap();
    let IncrementalPayload::V3(pack, ids) = &s4.payload else {
        panic!()
    };
    let distinct: std::collections::HashSet<_> = ids.iter().collect();
    let expected_bytes: u64 = distinct
        .into_iter()
        .map(|id| path(store, id).metadata().unwrap().len())
        .sum();
    assert_eq!(pack.compressed_bytes, expected_bytes);
    f.assert_restores(&s4, &data);
    data[0] ^= 1;
    f.assert_restores(&s0, &data);
    assert!(store.verify(true).problems.is_empty());
}

#[test]
fn reused_decoder_recovers_after_errors_and_enforces_block_limit() {
    let f = Fixture::new("chunk-decoder-reuse");
    let raw = incompressible_bytes(BLOCK, 55);
    let id = hash::hex_of(&raw);
    let good_frame = zstd::bulk::compress(&raw, INCR_ZSTD_LEVEL).unwrap();
    let good_path = f.dir.join("good.chunk");
    fs::write(&good_path, &good_frame).unwrap();

    // Streaming frames omit frame_content_size: BlockDecoder must accept one
    // up to BLOCK bytes and reject one exceeding BLOCK bytes even without a
    // content-size header.
    let stream_encode = |payload: &[u8]| {
        let mut enc = zstd::stream::write::Encoder::new(Vec::new(), INCR_ZSTD_LEVEL).unwrap();
        enc.write_all(payload).unwrap();
        enc.finish().unwrap()
    };
    let stream_ok_raw = vec![0x42u8; BLOCK];
    let stream_ok_id = hash::hex_of(&stream_ok_raw);
    let stream_ok_frame = stream_encode(&stream_ok_raw);
    assert_eq!(
        zstd::zstd_safe::get_frame_content_size(&stream_ok_frame).unwrap(),
        None
    );
    let stream_ok_path = f.dir.join("stream-ok.chunk");
    fs::write(&stream_ok_path, &stream_ok_frame).unwrap();

    let stream_big_raw = vec![0x42u8; BLOCK + 1];
    let stream_big_id = hash::hex_of(&stream_big_raw);
    let stream_big_frame = stream_encode(&stream_big_raw);
    assert_eq!(
        zstd::zstd_safe::get_frame_content_size(&stream_big_frame).unwrap(),
        None
    );
    let stream_big_path = f.dir.join("stream-big.chunk");
    fs::write(&stream_big_path, &stream_big_frame).unwrap();

    let bad_path = f.dir.join("bad.chunk");
    let mut decoder = BlockDecoder::new().unwrap();
    assert_eq!(
        decoder.inspect(&good_path, &id).unwrap(),
        Some(good_frame.len() as u64)
    );
    for corrupt in [
        vec![],
        good_frame[..good_frame.len() - 1].to_vec(),
        [good_frame.as_slice(), &zstd::bulk::compress(&[], 1).unwrap()].concat(),
        zstd::bulk::compress(&[], 1).unwrap(),
        zstd::bulk::compress(&vec![0u8; BLOCK + 1], 1).unwrap(),
        zstd::bulk::compress(b"wrong content", 1).unwrap(),
    ] {
        fs::write(&bad_path, corrupt).unwrap();
        assert_eq!(decoder.inspect(&bad_path, &id).unwrap(), None);
    }
    assert_eq!(
        decoder.inspect(&stream_big_path, &stream_big_id).unwrap(),
        None
    );
    let (decoded_stream, stream_len) = decoder.read_block(&stream_ok_path, &stream_ok_id).unwrap();
    assert_eq!(stream_len, stream_ok_frame.len() as u64);
    assert_eq!(decoded_stream, stream_ok_raw.as_slice());

    let (decoded, len) = decoder.read_block(&good_path, &id).unwrap();
    assert_eq!(len, good_frame.len() as u64);
    assert_eq!(decoded, raw.as_slice());
}
