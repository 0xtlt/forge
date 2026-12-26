//! V3 stores the same canonical stream as a solid pack. Only its physical
//! representation changes. The ordered block list lives in the atomic record.
//! GC uses filenames (including suffix) to distinguish blocks from solid packs.
use super::*;

pub(super) const MAX_COMPRESSED: u64 = 128 << 20;
pub(super) const RAW_LIMIT: u64 = 1 << 30;
pub(super) const SUFFIX: &str = ".chunk";
const BLOCK: usize = 1 << 20;
const MAX_ENCODED: u64 = 2 * BLOCK as u64;
// One partial block before each large file, plus the final tail.
pub(super) const MAX_BLOCKS: usize =
    ((RAW_LIMIT + MAX_INCR_FRAMING) as usize / BLOCK) + RAW_LIMIT as usize / BLOCK + 1;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid incremental chunk")
}

fn path(store: &Store, id: &str) -> PathBuf {
    store.incr_pack_path(id).with_extension("chunk")
}

// A hit only predicts savings. It can disappear or be damaged, even empty:
// the encoder stages its own bytes and publish verifies or repairs any
// existing object. Do not judge content here, or damage would steer every
// later session to a solid pack and never be repaired.
pub(super) fn select(store: &Store, k1: &str, raw: u64, files: &[(&str, &Path, u64)]) -> bool {
    if raw < 4 * BLOCK as u64 || !valid_blob_id(k1) {
        return false;
    }
    if raw <= MAX_INCREMENTAL_SESSION_BYTES {
        let blocks: u64 = files.iter().map(|(_, _, len)| len / BLOCK as u64).sum();
        if blocks == 0 || (has_seed(store, k1) && !sample_hits(store, files, blocks, raw)) {
            return false;
        }
    }
    links_available(store).is_ok()
}

// Look at a bounded number of headers, never the entire store. Re-seed
// after eviction or a run of solid packs so future edits can share again.
fn has_seed(store: &Store, k1: &str) -> bool {
    let dir = store.incr_dir(k1);
    if store.check_dirs(&dir).is_err() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.take(8).flatten().any(|entry| {
        let mut header = [0; INCR_RECORD_HEADER_V3.len()];
        entry.file_name().to_str().is_some_and(valid_blob_id)
            && open_regular(&entry.path())
                .and_then(|mut file| file.read_exact(&mut header))
                .is_ok()
            && header == INCR_RECORD_HEADER_V3.as_bytes()
    })
}

// Only full blocks in independently aligned payloads have known offsets.
// Sample evenly spaced midpoints, reading at most 4 MiB or 1/4 of the input.
fn sample_hits(store: &Store, files: &[(&str, &Path, u64)], blocks: u64, raw: u64) -> bool {
    let count = blocks.min(4).min(raw / (4 * BLOCK as u64));
    let mut buf = vec![0; BLOCK];
    let mut seen = std::collections::HashSet::new();
    let mut start = 0;
    let mut i = 0;
    for &(_, file, len) in files {
        let end = start + len / BLOCK as u64;
        while i < count {
            let index = (2 * i + 1) * blocks / (2 * count);
            if index >= end {
                break;
            }
            i += 1;
            let offset = (index - start) * BLOCK as u64;
            if open_regular(file)
                .and_then(|mut f| {
                    f.seek(io::SeekFrom::Start(offset))?;
                    f.read_exact(&mut buf)
                })
                .is_err()
            {
                continue;
            }
            let id = hash::hex_of(&buf);
            let dest = path(store, &id);
            if !seen.insert(id) || (store.check_parent(&dest).is_ok() && open_block(&dest).is_ok())
            {
                return true;
            }
        }
        start = end;
    }
    false
}

const PROBES: u64 = 128;
const PROBE: usize = 64 << 10;
// Refuse above limit + limit / MARGIN. In 3500 random file orders of seven
// real sessions the projection was from 4% below to 15% above the final size.
// A wrong refusal costs a cold build in another checkout. Encoding for nothing
// costs far less. With 1/8, up to 0.5% of the sessions that exactly fill the
// limit were refused, none at 97% of it, and all of those 20% over it.
const MARGIN: u64 = 8;

/// Is this session so far over `limit` that encoding it would be wasted?
/// Compress 8 MiB spread over the input, at most a quarter of it, and
/// project the total. This only ever skips an optional write. Sessions close
/// to the limit, those that share blocks with themselves and those that
/// cannot be read go to the encoder, which enforces the exact limit.
pub(super) fn far_over_budget(files: &[(&str, &Path, u64)], raw: u64, limit: u64) -> bool {
    // Rust sessions compress about 3:1. Do not probe those likely to fit.
    if raw <= limit.saturating_mul(2) || raw < 4 * PROBES * PROBE as u64 {
        return false;
    }
    let Ok(projected) = project(files, raw) else {
        return false;
    };
    projected.is_some_and(|bytes| bytes > limit + limit / MARGIN)
}

// None if probes repeat. V3 stores equal blocks once, so the total could be
// much smaller than any projection.
fn project(files: &[(&str, &Path, u64)], raw: u64) -> io::Result<Option<u64>> {
    let mut encoder = zstd::bulk::Compressor::new(INCR_ZSTD_LEVEL)?;
    let mut seen = std::collections::HashSet::new();
    let mut buf = Vec::with_capacity(PROBE);
    let mut compressed = Vec::with_capacity(zstd::zstd_safe::compress_bound(PROBE));
    let (mut read, mut encoded) = (0, 0);
    let mut rest = files;
    let mut start = 0;
    let stride = raw / PROBES;
    for i in 0..PROBES {
        // One probe per stride, at a varying place so that no periodic
        // layout can hide between them, and never the same bytes twice.
        let jitter = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        let at = i * stride + (((stride - PROBE as u64) * jitter) >> 32);
        while let Some((&(_, _, len), next)) = rest.split_first()
            && at >= start + len
        {
            start += len;
            rest = next;
        }
        let mut offset = at - start;
        // Blocks start at multiples of BLOCK in a large file. Use the same
        // few places in each so that probes of equal blocks can be equal.
        if rest.first().is_some_and(|f| f.2 >= BLOCK as u64) {
            offset -= offset % PROBE as u64;
        }
        buf.clear();
        for &(_, file, len) in rest {
            let want = (len - offset).min((PROBE - buf.len()) as u64);
            if want != 0 {
                let mut file = open_regular(file)?;
                file.seek(io::SeekFrom::Start(offset))?;
                if file.take(want).read_to_end(&mut buf)? as u64 != want {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            offset = 0;
            if buf.len() == PROBE {
                break;
            }
        }
        compressed.clear();
        let len = encoder.compress_to_buffer(&buf, &mut compressed)?;
        // Repeated runs of zeros cost nothing and say nothing.
        if len > PROBE / 16 && !seen.insert(blake3::hash(&buf)) {
            return Ok(None);
        }
        read += buf.len() as u64;
        encoded += len as u64;
    }
    Ok(Some(
        (encoded as u128 * raw as u128 / read.max(1) as u128) as u64,
    ))
}

fn links_available(store: &Store) -> io::Result<()> {
    let src = store.tmp_path();
    store.with_store_parent(&src, || create_private_file(&src))?;
    let src = TempFileGuard::new(src);
    let dst = store.tmp_path();
    fs::hard_link(&src.path, &dst)?;
    drop(TempFileGuard::new(dst));
    Ok(())
}

#[cfg(test)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct PerfCounts {
    compressors_created: usize,
    decompressors_created: usize,
    blocks_compressed: usize,
    blocks_decompressed: usize,
    publish_reused_fast: usize,
    publish_reused_reverified: usize,
}

#[cfg(test)]
thread_local! {
    static PERF: std::cell::Cell<PerfCounts> = const {
        std::cell::Cell::new(PerfCounts {
            compressors_created: 0,
            decompressors_created: 0,
            blocks_compressed: 0,
            blocks_decompressed: 0,
            publish_reused_fast: 0,
            publish_reused_reverified: 0,
        })
    };
}

#[cfg(test)]
fn bump_perf(f: impl FnOnce(&mut PerfCounts)) {
    PERF.with(|cell| {
        let mut counts = cell.get();
        f(&mut counts);
        cell.set(counts);
    });
}

fn file_identity(file: &fs::File, md: &fs::Metadata) -> Option<FileIdentity> {
    #[cfg(unix)]
    {
        let _ = file;
        FileIdentity::from_metadata(md)
    }
    #[cfg(not(unix))]
    {
        let _ = md;
        FileIdentity::from_file(file)
    }
}

fn get_or_init_compressor<'a>(
    slot: &'a mut Option<zstd::bulk::Compressor<'static>>,
) -> io::Result<&'a mut zstd::bulk::Compressor<'static>> {
    if slot.is_none() {
        *slot = Some(zstd::bulk::Compressor::new(INCR_ZSTD_LEVEL)?);
        #[cfg(test)]
        bump_perf(|c| c.compressors_created += 1);
    }
    Ok(slot.as_mut().expect("compressor initialized"))
}

fn get_or_init_decoder(slot: &mut Option<BlockDecoder>) -> io::Result<&mut BlockDecoder> {
    if slot.is_none() {
        *slot = Some(BlockDecoder::new()?);
    }
    Ok(slot.as_mut().expect("decoder initialized"))
}

/// Reusable decompression context and scratch buffers for verifying and
/// decoding single-frame incremental chunks without per-block allocations.
struct BlockDecoder {
    decoder: zstd::bulk::Decompressor<'static>,
    encoded: Vec<u8>,
    raw: Vec<u8>,
}

impl BlockDecoder {
    fn new() -> io::Result<Self> {
        let mut decoder = zstd::bulk::Decompressor::new()?;
        decoder.window_log_max(BLOCK.ilog2())?;
        #[cfg(test)]
        bump_perf(|c| c.decompressors_created += 1);
        Ok(Self {
            decoder,
            encoded: Vec::new(),
            raw: vec![0; BLOCK],
        })
    }

    /// Reads and decodes a single-frame chunk from an already-opened regular
    /// file into `self.encoded` and `self.raw`. Returns `Ok(None)` when the
    /// file was read cleanly but its contents are invalid. Open, metadata, and
    /// read errors (including concurrent size changes) return `Err` and never
    /// authorize replacement.
    fn decode_file(
        &mut self,
        file: &fs::File,
        len: u64,
        expected_raw_len: Option<usize>,
    ) -> io::Result<Option<usize>> {
        if !(1..=MAX_ENCODED).contains(&len) {
            return Ok(None);
        }
        self.encoded.clear();
        self.encoded.reserve(len as usize + 1);
        file.take(len + 1).read_to_end(&mut self.encoded)?;
        if self.encoded.len() as u64 != len {
            return Err(io::Error::other("incremental chunk changed while reading"));
        }
        if zstd::zstd_safe::find_frame_compressed_size(&self.encoded).ok()
            != Some(self.encoded.len())
        {
            return Ok(None);
        }
        match zstd::zstd_safe::get_frame_content_size(&self.encoded) {
            Ok(Some(content_size)) => {
                if content_size == 0
                    || content_size > BLOCK as u64
                    || expected_raw_len.is_some_and(|want| content_size != want as u64)
                {
                    return Ok(None);
                }
            }
            Ok(None) => {}
            Err(_) => return Ok(None),
        }
        #[cfg(test)]
        bump_perf(|c| c.blocks_decompressed += 1);
        let Ok(n) = self
            .decoder
            .decompress_to_buffer(&self.encoded, &mut self.raw[..BLOCK])
        else {
            return Ok(None);
        };
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(n))
    }

    /// Verifies an already-opened regular file against block digest `id`.
    /// Returns `Ok(Some((raw_len, encoded_len)))` when intact, or `Ok(None)`
    /// when the file was read cleanly but its contents do not match `id`.
    fn inspect_open(&mut self, file: &fs::File, len: u64, id: &str) -> io::Result<Option<(usize, u64)>> {
        let Some(raw_len) = self.decode_file(file, len, None)? else {
            return Ok(None);
        };
        if hash::hex_of(&self.raw[..raw_len]) != id {
            return Ok(None);
        }
        Ok(Some((raw_len, len)))
    }

    /// Opens `path` without following links and verifies it against `id`.
    fn inspect(&mut self, path: &Path, id: &str) -> io::Result<Option<u64>> {
        let file = open_block(path)?;
        let len = file.metadata()?.len();
        Ok(self.inspect_open(&file, len, id)?.map(|(_, encoded_len)| encoded_len))
    }

    /// Reads and verifies `path` against `id`, returning the decoded bytes
    /// (borrowed from `self.raw`) and the on-disk encoded length.
    fn read_block(&mut self, path: &Path, id: &str) -> io::Result<(&[u8], u64)> {
        let file = open_block(path)?;
        let len = file.metadata()?.len();
        let (raw_len, encoded_len) = self.inspect_open(&file, len, id)?.ok_or_else(invalid)?;
        Ok((&self.raw[..raw_len], encoded_len))
    }
}

struct VerifiedExisting {
    len: u64,
    /// Present when `FileIdentity` was already settled before verification and
    /// unchanged after reading, allowing `publish` to skip re-reading if the
    /// same inode identity still lives at `dest` under `incr.lock`.
    settled_identity: Option<FileIdentity>,
}

enum StagedBlock {
    Staged(TempFileGuard),
    Reused(VerifiedExisting),
}

/// Stage each distinct new or damaged block once, reusing already-verified
/// on-disk blocks without re-compressing or creating temporary files. No
/// object is visible before the entire session has passed leak scanning and
/// admission.
pub(super) struct Staged {
    limit: u64,
    stream_bytes: u64,
    order: Vec<String>,
    blocks: HashMap<String, StagedBlock>,
    pub(super) bytes: u64,
}

pub(super) struct Encoder<'a> {
    store: &'a Store,
    buf: Vec<u8>,
    compressor: Option<zstd::bulk::Compressor<'static>>,
    compressed: Vec<u8>,
    decoder: Option<BlockDecoder>,
    staged: Staged,
}

impl<'a> Encoder<'a> {
    pub(super) fn new(store: &'a Store, limit: u64) -> Self {
        Self {
            store,
            buf: Vec::with_capacity(BLOCK),
            compressor: None,
            compressed: Vec::new(),
            decoder: None,
            staged: Staged {
                limit: limit.min(MAX_COMPRESSED),
                stream_bytes: 0,
                order: Vec::new(),
                blocks: HashMap::new(),
                bytes: 0,
            },
        }
    }

    pub(super) fn push(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        self.staged.stream_bytes += bytes.len() as u64;
        while !bytes.is_empty() {
            let n = bytes.len().min(BLOCK - self.buf.len());
            self.buf.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if self.buf.len() == BLOCK {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    // Align large payloads independently of changes in preceding files.
    pub(super) fn start_payload(&mut self, len: u64) -> io::Result<()> {
        if len >= BLOCK as u64 {
            self.flush_block()?;
        }
        Ok(())
    }

    // Reuse an already-cached block when it is intact on disk. Comparing the
    // decoded payload directly against `self.buf` avoids both re-compression
    // and a second BLAKE3 pass. Any missing, corrupt, or unreadable entry
    // returns `None` so the caller stages fresh bytes for publication, repair,
    // or solid fallback.
    fn try_reuse_existing(&mut self, dest: &Path) -> Option<VerifiedExisting> {
        if self.store.check_parent(dest).is_err() {
            return None;
        }
        let started = SystemTime::now();
        let file = open_block(dest).ok()?;
        let md = file.metadata().ok()?;
        let len = md.len();
        if !(1..=MAX_ENCODED).contains(&len) {
            return None;
        }
        let identity = file_identity(&file, &md);
        let decoder = get_or_init_decoder(&mut self.decoder).ok()?;
        let raw_len = decoder
            .decode_file(&file, len, Some(self.buf.len()))
            .ok()??;
        if identity.is_some() && FileIdentity::from_file(&file) != identity {
            return None;
        }
        if &decoder.raw[..raw_len] != self.buf.as_slice() {
            return None;
        }
        Some(VerifiedExisting {
            len,
            settled_identity: identity.filter(|id| id.settled(started)),
        })
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let id = hash::hex_of(&self.buf);
        if !self.staged.blocks.contains_key(&id) {
            let dest = path(self.store, &id);
            if let Some(existing) = self.try_reuse_existing(&dest) {
                self.staged.bytes += existing.len;
                if self.staged.bytes > self.staged.limit {
                    return Err(io::ErrorKind::FileTooLarge.into());
                }
                self.staged
                    .blocks
                    .insert(id.clone(), StagedBlock::Reused(existing));
            } else {
                let compressor = get_or_init_compressor(&mut self.compressor)?;
                self.compressed.clear();
                self.compressed
                    .reserve(zstd::zstd_safe::compress_bound(self.buf.len()));
                compressor.compress_to_buffer(&self.buf, &mut self.compressed)?;
                #[cfg(test)]
                bump_perf(|c| c.blocks_compressed += 1);
                let len = self.compressed.len() as u64;
                self.staged.bytes += len;
                if self.staged.bytes > self.staged.limit || len > MAX_ENCODED {
                    return Err(io::ErrorKind::FileTooLarge.into());
                }
                let tmp = self.store.tmp_path();
                let mut file = self
                    .store
                    .with_store_parent(&tmp, || create_private_file(&tmp))?;
                let guard = TempFileGuard::new(tmp);
                file.write_all(&self.compressed)?;
                self.staged
                    .blocks
                    .insert(id.clone(), StagedBlock::Staged(guard));
            }
        }
        self.staged.order.push(id);
        self.buf.clear();
        Ok(())
    }

    pub(super) fn finish(mut self) -> io::Result<Staged> {
        self.flush_block()?;
        Ok(self.staged)
    }
}

impl Staged {
    /// Link complete files without replacement under shared incr.lock. A
    /// racing publisher may win. Validate its bytes before committing a
    /// reference. Already-verified reused blocks are confirmed under
    /// incr.lock (skipping re-decompression when their settled identity still
    /// matches). Never overwrite an existing object in place. None asks for
    /// a solid pack, which needs neither this link nor an unusable block.
    pub(super) fn publish(
        &self,
        store: &Store,
        pack: &mut IncrementalPack,
    ) -> io::Result<Option<Vec<String>>> {
        let mut bytes = 0;
        let mut decoder = None;
        // Confirm reused blocks first so a concurrent deletion or corruption
        // fails before linking any new objects into the store.
        for (id, block) in &self.blocks {
            let StagedBlock::Reused(existing) = block else {
                continue;
            };
            let dest = path(store, id);
            store.check_parent(&dest)?;
            let file = open_block(&dest)?;
            let md = file.metadata()?;
            let len = if existing.settled_identity.is_some()
                && file_identity(&file, &md) == existing.settled_identity
            {
                #[cfg(test)]
                bump_perf(|c| c.publish_reused_fast += 1);
                existing.len
            } else {
                #[cfg(test)]
                bump_perf(|c| c.publish_reused_reverified += 1);
                get_or_init_decoder(&mut decoder)?
                    .inspect_open(&file, md.len(), id)?
                    .ok_or_else(invalid)?
                    .1
            };
            bytes += len;
        }
        for (id, block) in &self.blocks {
            let StagedBlock::Staged(tmp) = block else {
                continue;
            };
            let dest = path(store, id);
            let linked = store.with_store_parent(&dest, || fs::hard_link(&tmp.path, &dest));
            let stored = match linked {
                Ok(()) => Ok(fs::metadata(&tmp.path)?.len()),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    match reuse_or_repair(store, &dest, id, &tmp.path, &mut decoder) {
                        Err(e) if !may_persist(&dest, &e) => return Err(e),
                        result => result,
                    }
                }
                Err(e) => Err(e),
            };
            match stored {
                Ok(len) => bytes += len,
                Err(e) if pack.raw_bytes > MAX_INCREMENTAL_SESSION_BYTES => return Err(e),
                Err(_) => return Ok(None),
            }
        }
        if bytes > self.limit {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        pack.compressed_bytes = bytes;
        Ok(Some(self.order.clone()))
    }

    // Only when a block cannot be linked or used. The original source may
    // have changed since leak scanning. Use the verified frames (staged temp
    // files or content-addressed store blocks), including repeated IDs, and
    // enforce the budget again for the single solid stream.
    pub(super) fn solid(
        &self,
        store: &Store,
        pack: &mut IncrementalPack,
    ) -> io::Result<TempFileGuard> {
        if pack.raw_bytes > MAX_INCREMENTAL_SESSION_BYTES {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        let tmp = store.tmp_path();
        let file = store.with_store_parent(&tmp, || create_private_file(&tmp))?;
        let guard = TempFileGuard::new(tmp);
        let mut encoder =
            zstd::stream::write::Encoder::new(io::BufWriter::new(file), INCR_ZSTD_LEVEL)?;
        encoder.set_pledged_src_size(Some(self.stream_bytes))?;
        let mut decoder = BlockDecoder::new()?;
        for id in &self.order {
            let (raw, _) = match &self.blocks[id] {
                StagedBlock::Staged(tmp) => {
                    store.check_parent(&tmp.path)?;
                    decoder.read_block(&tmp.path, id)?
                }
                StagedBlock::Reused(_) => {
                    let src = path(store, id);
                    store.check_parent(&src)?;
                    decoder.read_block(&src, id)?
                }
            };
            encoder.write_all(raw)?;
            if encoder.get_ref().get_ref().metadata()?.len() > self.limit {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
        }
        let mut writer = encoder.finish()?;
        writer.flush()?;
        pack.compressed_bytes = writer.get_ref().metadata()?.len();
        if pack.compressed_bytes > self.limit {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        Ok(guard)
    }
}

/// Never follows a link, whatever the platform.
fn open_block(path: &Path) -> io::Result<fs::File> {
    #[cfg(not(unix))]
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(invalid());
    }
    open_regular(path)
}

/// The caller holds shared incr.lock, which excludes both collectors.
/// Serialize only repairs and recheck after waiting for another writer.
/// Readers may still have the damaged inode open, so replace it atomically.
fn reuse_or_repair(
    store: &Store,
    dest: &Path,
    id: &str,
    staged: &Path,
    decoder: &mut Option<BlockDecoder>,
) -> io::Result<u64> {
    let decoder = get_or_init_decoder(decoder)?;
    if let Some(len) = decoder.inspect(dest, id)? {
        return Ok(len);
    }
    store.check_parent(staged)?;
    if decoder.inspect(staged, id)?.is_none() {
        return Err(invalid());
    }
    // Keep the exact frame that was verified. Reopening its path for a repair
    // could publish different bytes, and moving it would break solid fallback.
    let replacement = decoder.encoded.clone();
    let lock = store.open_control_file("incr-repair.lock")?;
    let Some(_repair) = try_lock_bounded(lock, Duration::from_secs(2))? else {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "incremental chunk repair is busy",
        ));
    };
    store.check_parent(dest)?;
    if let Some(len) = decoder.inspect(dest, id)? {
        return Ok(len);
    }
    store.write_file(dest, &replacement)?;
    Ok(replacement.len() as u64)
}

/// Would the next build likely meet this error on `dest` again? Then a
/// solid pack stores the session and the entry stays as it is. Lock
/// contention, a full disk or a lack of descriptors or memory say nothing
/// about the entry. Skip those sessions, and a later build tries again.
/// A device error can be either, and storing a solid pack is safe for both.
fn may_persist(dest: &Path, e: &io::Error) -> bool {
    #[cfg(unix)]
    if e.raw_os_error() == Some(libc::EIO) {
        return true;
    }
    e.kind() == io::ErrorKind::PermissionDenied
        || fs::symlink_metadata(dest).is_ok_and(|m| !m.is_file())
}

/// Reuses a single zstd decompressor across chunk inventory audits.
#[derive(Default)]
pub(super) struct Auditor {
    decoder: Option<BlockDecoder>,
}

impl Auditor {
    // A collector can unlink an object after a read-only audit lists its shard.
    // Only inventory tolerates disappearance. A live record still needs every ID.
    pub(super) fn audit_entry(&mut self, entry: &fs::DirEntry, id: &str) -> io::Result<()> {
        let checked = entry.file_type().and_then(|kind| {
            if !kind.is_file() {
                return Err(invalid());
            }
            get_or_init_decoder(&mut self.decoder)?
                .read_block(&entry.path(), id)
                .map(|_| ())
        });
        match checked {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            result => result,
        }
    }
}

#[cfg(test)]
fn audit_entry(entry: &fs::DirEntry, id: &str) -> io::Result<()> {
    Auditor::default().audit_entry(entry, id)
}

/// Block and stream digests decide whether the content is right. A repair
/// can leave a frame of another length (zstd version or level), so the total
/// in the record is not compared. The bytes read stay under a fixed budget.
struct Reader<'a> {
    store: &'a Store,
    ids: std::slice::Iter<'a, String>,
    seen: std::collections::HashSet<&'a str>,
    budget: u64,
    decoder: Option<BlockDecoder>,
    raw_len: usize,
    raw_pos: usize,
}

impl<'a> Reader<'a> {
    fn new(store: &'a Store, ids: &'a [String], budget: u64) -> Self {
        Self {
            store,
            ids: ids.iter(),
            seen: Default::default(),
            budget,
            decoder: None,
            raw_len: 0,
            raw_pos: 0,
        }
    }
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.raw_pos == self.raw_len {
            let Some(id) = self.ids.next() else {
                return Ok(0);
            };
            let src = path(self.store, id);
            self.store.check_parent(&src)?;
            let decoder = get_or_init_decoder(&mut self.decoder)?;
            let (raw, len) = decoder.read_block(&src, id)?;
            if self.seen.insert(id) {
                self.budget = self.budget.checked_sub(len).ok_or_else(invalid)?;
            }
            self.raw_len = raw.len();
            self.raw_pos = 0;
        }
        let decoder = self.decoder.as_ref().expect("decoder initialized");
        let available = &decoder.raw[self.raw_pos..self.raw_len];
        let n = buf.len().min(available.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.raw_pos += n;
        Ok(n)
    }
}

pub(super) fn decode(
    store: &Store,
    pack: &IncrementalPack,
    ids: &[String],
    sink: PackSink<'_>,
) -> io::Result<()> {
    let reader = Reader::new(store, ids, MAX_COMPRESSED);
    extract_incremental_stream(
        reader,
        &pack.sha,
        Some(pack.raw_bytes),
        Some(pack.file_count),
        RAW_LIMIT,
        sink,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
