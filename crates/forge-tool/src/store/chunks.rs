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

/// Stage each distinct block once. No object is visible before the entire
/// session has passed leak scanning and admission.
pub(super) struct Staged {
    limit: u64,
    order: Vec<String>,
    files: HashMap<String, TempFileGuard>,
    pub(super) bytes: u64,
}

pub(super) struct Encoder<'a> {
    store: &'a Store,
    buf: Vec<u8>,
    staged: Staged,
}

impl<'a> Encoder<'a> {
    pub(super) fn new(store: &'a Store, limit: u64) -> Self {
        Self {
            store,
            buf: Vec::with_capacity(BLOCK),
            staged: Staged {
                limit: limit.min(MAX_COMPRESSED),
                order: Vec::new(),
                files: HashMap::new(),
                bytes: 0,
            },
        }
    }

    pub(super) fn push(&mut self, mut bytes: &[u8]) -> io::Result<()> {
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

    fn flush_block(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let id = hash::hex_of(&self.buf);
        if !self.staged.files.contains_key(&id) {
            let data = zstd::bulk::compress(&self.buf, INCR_ZSTD_LEVEL)?;
            self.staged.bytes += data.len() as u64;
            if self.staged.bytes > self.staged.limit || data.len() as u64 > MAX_ENCODED {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            let tmp = self.store.tmp_path();
            let mut file = self
                .store
                .with_store_parent(&tmp, || create_private_file(&tmp))?;
            let guard = TempFileGuard::new(tmp);
            file.write_all(&data)?;
            self.staged.files.insert(id.clone(), guard);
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
    /// reference. Never overwrite an existing object in place.
    pub(super) fn publish(
        self,
        store: &Store,
        pack: &mut IncrementalPack,
    ) -> io::Result<Vec<String>> {
        let mut bytes = 0;
        for (id, tmp) in self.files {
            let dest = path(store, &id);
            bytes += match store.with_store_parent(&dest, || fs::hard_link(&tmp.path, &dest)) {
                Ok(()) => fs::metadata(&tmp.path)?.len(),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => read_block(&dest, &id)?.1,
                Err(e) => return Err(e),
            };
        }
        if bytes > self.limit {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        pack.compressed_bytes = bytes;
        Ok(self.order)
    }
}

/// A single zstd frame, bounded on both sides even if the file grows during
/// the read. Reject extra frames, trailing garbage and oversized windows.
pub(super) fn read_block(path: &Path, id: &str) -> io::Result<(Vec<u8>, u64)> {
    #[cfg(not(unix))]
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(invalid());
    }
    let file = open_regular(path)?;
    let len = file.metadata()?.len();
    if !(1..=MAX_ENCODED).contains(&len) {
        return Err(invalid());
    }
    let mut encoded = Vec::with_capacity(len as usize + 1);
    file.take(len + 1).read_to_end(&mut encoded)?;
    if encoded.len() as u64 != len
        || zstd::zstd_safe::find_frame_compressed_size(&encoded).ok() != Some(encoded.len())
    {
        return Err(invalid());
    }
    let mut decoder = zstd::bulk::Decompressor::new()?;
    decoder.window_log_max(BLOCK.ilog2())?;
    let raw = decoder.decompress(&encoded, BLOCK).map_err(|_| invalid())?;
    if raw.is_empty() || hash::hex_of(&raw) != id {
        return Err(invalid());
    }
    Ok((raw, len))
}

struct Reader<'a> {
    store: &'a Store,
    ids: std::slice::Iter<'a, String>,
    seen: std::collections::HashSet<&'a str>,
    remaining: u64,
    block: io::Cursor<Vec<u8>>,
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.block.read(buf)?;
        if n != 0 {
            return Ok(n);
        }
        let Some(id) = self.ids.next() else {
            return if self.remaining == 0 {
                Ok(0)
            } else {
                Err(invalid())
            };
        };
        let src = path(self.store, id);
        self.store.check_parent(&src)?;
        let (raw, len) = read_block(&src, id)?;
        if self.seen.insert(id) {
            self.remaining = self.remaining.checked_sub(len).ok_or_else(invalid)?;
        }
        self.block = io::Cursor::new(raw);
        self.block.read(buf)
    }
}

pub(super) fn decode(
    store: &Store,
    pack: &IncrementalPack,
    ids: &[String],
    sink: PackSink<'_>,
) -> io::Result<()> {
    let reader = Reader {
        store,
        ids: ids.iter(),
        seen: Default::default(),
        remaining: pack.compressed_bytes,
        block: io::Cursor::default(),
    };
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
