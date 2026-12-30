//! The text of the dependency modules that a previous large link kept.
//! A source edit can use the same selection when both its roots and the
//! dependency generation match. Each block is ordinary, parseable Forge IR.
use super::{Loaded, par_map, scan_bytes};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

type Digest = [u8; 32];
const MAX_PACKED: usize = 256 << 20;
// Dependency key, root key and trailing checksum.
const ENVELOPE: usize = 3 * 32;
const STREAM_BUF_BYTES: usize = 64 << 10;

pub(super) struct Snapshot {
    pub(super) roots: Digest,
    bytes: Vec<u8>,
    blocks: Vec<std::ops::Range<usize>>,
}

impl Snapshot {
    pub(super) fn parse(&self, paths: &[PathBuf]) -> Option<Vec<Loaded>> {
        par_map(paths.iter().collect(), |i, path| {
            let bytes = forge_ir::sidecar::decode(self.bytes[self.blocks[i].clone()].to_vec()).ok()?;
            let f = scan_bytes(path, bytes, true).ok()?;
            let private = f.private.clone();
            let asm_syms = f.asm_syms.clone();
            let level = f.level;
            let opt_size = f.opt_size;
            let module = f.into_module_for_merge().ok()?;
            Some(Loaded { module, private, asm_syms, level, opt_size })
        })
        .into_iter()
        .map(Option::flatten)
        .collect()
    }
}

pub(super) struct Location {
    path: PathBuf,
    hint: PathBuf,
    key: Digest,
}

impl Location {
    pub(super) fn new(root: &Path, deps: &str, program: &str, compiler: &std::ffi::OsStr) -> Self {
        let mut hash = blake3::Hasher::new();
        hash.update(b"forge pruned dependencies 1");
        hash.update(blake3::hash(compiler.as_encoded_bytes()).as_bytes());
        hash.update(deps.as_bytes());
        hash.update(program.as_bytes());
        let key = *hash.finalize().as_bytes();
        let path = root.join(deps).join(format!("{}.pruned", blake3::Hash::from(key)));
        Self { path, hint: Self::hint(root, program), key }
    }

    pub(super) fn hint(root: &Path, program: &str) -> PathBuf {
        root.join("hints").join(format!("pruned-{program}"))
    }

    pub(super) fn for_deps(deps: &str) -> Option<Self> {
        Some(Self::new(&super::cache_root()?, deps, super::PROGRAM.get()?, &std::env::var_os("__FORGE_LTO_CACHE_ID")?))
    }

    pub(super) fn read(&self, count: usize) -> Option<Snapshot> {
        let file = std::fs::File::open(&self.path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(ENVELOPE..=MAX_PACKED).contains(&len) {
            return None;
        }
        let mut bytes = Vec::with_capacity(len);
        file.take(len as u64).read_to_end(&mut bytes).ok()?;
        let (payload, digest) = bytes.split_at_checked(len - 32)?;
        if blake3::hash(payload).as_bytes() != digest {
            return None;
        }
        let (key, rest) = payload.split_first_chunk::<32>()?;
        if *key != self.key {
            return None;
        }
        let (&roots, mut rest) = rest.split_first_chunk::<32>()?;
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let (len, tail) = rest.split_first_chunk::<8>()?;
            let (block, tail) = tail.split_at_checked(usize::try_from(u64::from_le_bytes(*len)).ok()?)?;
            let end = payload.len() - tail.len();
            blocks.push(end - block.len()..end);
            rest = tail;
        }
        if !rest.is_empty() {
            return None;
        }
        Some(Snapshot { roots, bytes, blocks })
    }

    pub(super) fn begin(&self, roots: Digest, count: usize) -> Option<StreamWriter> {
        self.begin_with_max_packed(roots, count, MAX_PACKED)
    }

    fn begin_with_max_packed(&self, roots: Digest, count: usize, max_packed: usize) -> Option<StreamWriter> {
        let writer = TempWriter::create(self, roots, max_packed).ok()?;
        let budget = max_packed.checked_sub(ENVELOPE)?;
        Some(StreamWriter {
            expected: count,
            packer: Packer::with_budget(budget),
            state: Mutex::new(StreamState {
                writer: Some(writer),
                next: 0,
                pending: vec![None; count],
            }),
        })
    }

    #[cfg(test)]
    pub(super) fn write(&self, roots: Digest, blocks: Vec<Vec<u8>>) {
        let Some(max_payload) = MAX_PACKED.checked_sub(32) else { return };
        let len = blocks.iter().try_fold(64usize, |len, b| len.checked_add(8)?.checked_add(b.len()));
        if len.is_none_or(|n| n > max_payload) {
            return;
        }
        let Ok(mut writer) = TempWriter::create(self, roots, MAX_PACKED) else {
            return;
        };
        for block in blocks {
            if writer.write_block(&block).is_err() {
                return;
            }
            drop(block);
        }
        let _ = writer.finish();
    }
}

/// Streams header, framed blocks, and trailing BLAKE3 digest through a
/// `BufWriter<File>` to a unique temporary file in the snapshot directory,
/// then atomically renames it into place on [`TempWriter::finish`].
/// Any early drop or error closes the handle and removes the temporary file.
struct TempWriter {
    target: PathBuf,
    hint: PathBuf,
    tmp: PathBuf,
    file: Option<BufWriter<std::fs::File>>,
    hasher: blake3::Hasher,
    payload_len: usize,
    max_payload: usize,
    cleanup_tmp: bool,
}

impl TempWriter {
    fn create(loc: &Location, roots: Digest, max_packed: usize) -> std::io::Result<Self> {
        if max_packed < ENVELOPE {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "snapshot cap below envelope"));
        }
        let Some(parent) = loc.path.parent() else {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "snapshot path has no parent"));
        };
        std::fs::create_dir_all(parent)?;
        let (tmp, file) = create_unique_temp(&loc.path)?;
        let mut writer = Self {
            target: loc.path.clone(),
            hint: loc.hint.clone(),
            tmp,
            file: Some(BufWriter::with_capacity(STREAM_BUF_BYTES, file)),
            hasher: blake3::Hasher::new(),
            payload_len: 0,
            max_payload: max_packed - 32,
            cleanup_tmp: true,
        };
        if let Err(err) = writer.write_hashed(&loc.key).and_then(|()| writer.write_hashed(&roots)) {
            writer.abort();
            return Err(err);
        }
        Ok(writer)
    }

    fn write_hashed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        let Some(file) = self.file.as_mut() else {
            return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "snapshot writer closed"));
        };
        file.write_all(bytes)?;
        self.hasher.update(bytes);
        self.payload_len += bytes.len();
        Ok(())
    }

    fn write_block(&mut self, block: &[u8]) -> std::io::Result<()> {
        let Some(next_len) = self.payload_len.checked_add(8).and_then(|n| n.checked_add(block.len())) else {
            self.abort();
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "snapshot size overflow"));
        };
        if next_len > self.max_payload {
            self.abort();
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "snapshot exceeds MAX_PACKED"));
        }
        let len_bytes = (block.len() as u64).to_le_bytes();
        if let Err(err) = self.write_hashed(&len_bytes).and_then(|()| self.write_hashed(block)) {
            self.abort();
            return Err(err);
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.file.take();
        if self.cleanup_tmp {
            let _ = std::fs::remove_file(&self.tmp);
            self.cleanup_tmp = false;
        }
    }

    fn finish(mut self) -> std::io::Result<()> {
        let Some(mut file) = self.file.take() else {
            return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "snapshot writer closed"));
        };
        let digest = self.hasher.finalize();
        file.write_all(digest.as_bytes())?;
        let inner = file.into_inner().map_err(std::io::IntoInnerError::into_error)?;
        drop(inner);
        std::fs::rename(&self.tmp, &self.target)?;
        self.cleanup_tmp = false;
        super::cache_note(&self.target, &self.hint);
        Ok(())
    }
}

impl Drop for TempWriter {
    fn drop(&mut self) {
        self.abort();
    }
}

fn create_unique_temp(target: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = target.with_extension(format!("tmp{pid}-{seq}"));
        match std::fs::File::create_new(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "could not allocate unique snapshot temp file"))
}

struct StreamState {
    writer: Option<TempWriter>,
    next: usize,
    pending: Vec<Option<Vec<u8>>>,
}

impl StreamState {
    fn abort(&mut self) {
        self.writer.take();
        self.pending.clear();
    }
}

/// Concurrent ordered streamer for pruned snapshot blocks.
/// Workers push finished blocks by file index; contiguous blocks from `0`
/// stream straight into [`TempWriter`] and drop their buffers immediately.
pub(super) struct StreamWriter {
    expected: usize,
    packer: Packer,
    state: Mutex<StreamState>,
}

impl StreamWriter {
    pub(super) fn packer(&self) -> &Packer {
        &self.packer
    }

    pub(super) fn abort(&self) {
        self.packer.abort();
        if let Ok(mut state) = self.state.lock() {
            state.abort();
        }
    }

    pub(super) fn push(&self, index: usize, block: Option<Vec<u8>>) {
        let Some(block) = block else {
            self.abort();
            return;
        };
        let Ok(mut state) = self.state.lock() else {
            self.packer.abort();
            return;
        };
        if state.writer.is_none() || index >= self.expected || index < state.next || state.pending[index].is_some() {
            self.packer.abort();
            state.abort();
            return;
        }
        if index > state.next {
            state.pending[index] = Some(block);
            return;
        }
        let mut current = Some(block);
        while let Some(bytes) = current {
            let write_res = state.writer.as_mut().expect("writer checked active").write_block(&bytes);
            drop(bytes);
            if write_res.is_err() {
                self.packer.abort();
                state.abort();
                return;
            }
            state.next += 1;
            let next = state.next;
            current = if next < self.expected {
                state.pending[next].take()
            } else {
                None
            };
        }
    }

    pub(super) fn finish(self) -> bool {
        let mut state = match self.state.into_inner() {
            Ok(state) => state,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.abort();
                return false;
            }
        };
        if state.next != self.expected {
            state.abort();
            return false;
        }
        let Some(writer) = state.writer.take() else {
            return false;
        };
        writer.finish().is_ok()
    }
}

/// Bound the compressed blocks retained by the workers, including frame lengths.
pub(super) struct Packer(AtomicUsize);

impl Packer {
    fn with_budget(budget: usize) -> Self {
        Self(AtomicUsize::new(budget))
    }

    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::with_budget(MAX_PACKED - ENVELOPE)
    }

    pub(super) fn block_text(
        &self,
        header_and_names: &str,
        private: usize,
        asm_syms: usize,
        level: u8,
        opt_size: forge_ir::OptSize,
        ir: &str,
    ) -> Option<Vec<u8>> {
        let (_, names) = header_and_names.split_once('\n')?;
        // write_body stores inputs above 256 MiB verbatim.
        if ir.len() > MAX_PACKED || self.0.load(Ordering::Relaxed) <= names.len() {
            self.0.store(0, Ordering::Relaxed);
            return None;
        }
        let mut bytes = Vec::new();
        let level_tag = super::format_opt_level(level, opt_size);
        writeln!(bytes, "{} {} {} {}", super::MAGIC, private, asm_syms, level_tag).ok()?;
        bytes.extend_from_slice(names.as_bytes());
        forge_ir::sidecar::write_body(&mut bytes, ir).ok()?;
        self.charge(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_binary(
        &self,
        private: &[String],
        asm_syms: &[String],
        level: u8,
        opt_size: forge_ir::OptSize,
        decls: &forge_ir::ModuleDecls,
        funcs: &[forge_ir::sidecar::BinFuncEntry],
        raw_bodies: &[u8],
        keep: &[bool],
    ) -> Option<Vec<u8>> {
        if self.0.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let level_tag = super::format_opt_level(level, opt_size);
        let header = format!("{} {} {} {}\n", super::MAGIC_BIN, private.len(), asm_syms.len(), level_tag);
        let names = private.iter().chain(asm_syms);
        let prefix_len = names.clone().try_fold(header.len(), |len, name| len.checked_add(name.len())?.checked_add(1))?;
        // Reserve the snapshot envelope, block length, and binary marker.
        let max_payload = (MAX_PACKED - ENVELOPE - 8 - 4).checked_sub(prefix_len)?;
        let payload = forge_ir::sidecar::encode_pruned_binary(decls, funcs, raw_bodies, keep, max_payload).ok()?;
        let mut bytes = header.into_bytes();
        for n in names {
            bytes.extend_from_slice(n.as_bytes());
            bytes.push(b'\n');
        }
        forge_ir::sidecar::write_binary_body(&mut bytes, &payload).ok()?;
        self.charge(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_wire(
        &self,
        private: &[String],
        asm_syms: &[String],
        level: u8,
        opt_size: forge_ir::OptSize,
        decls: &forge_ir::ModuleDecls,
        funcs: &[forge_ir::sidecar::BinFuncEntry],
        raw_bodies: &[u8],
        keep: &[bool],
    ) -> Option<Vec<u8>> {
        if self.0.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let level_tag = super::format_opt_level(level, opt_size);
        let header = format!("{} {} {} {}\n", super::wire_magic(decls), private.len(), asm_syms.len(), level_tag);
        let names = private.iter().chain(asm_syms);
        let prefix_len = names.clone().try_fold(header.len(), |len, name| len.checked_add(name.len())?.checked_add(1))?;
        let max_payload = (MAX_PACKED - ENVELOPE - 8 - 4).checked_sub(prefix_len)?;
        let payload = forge_ir::sidecar::encode_pruned_wire(decls, funcs, raw_bodies, keep, max_payload).ok()?;
        let mut bytes = header.into_bytes();
        for n in names {
            bytes.extend_from_slice(n.as_bytes());
            bytes.push(b'\n');
        }
        forge_ir::sidecar::write_binary_body(&mut bytes, &payload).ok()?;
        self.charge(bytes)
    }

    pub(super) fn abort(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    fn charge(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let cost = bytes.len() + 8;
        let before = self.0.update(Ordering::Relaxed, Ordering::Relaxed, |left| left.saturating_sub(cost));
        (cost <= before).then_some(bytes)
    }
}

pub(super) fn root_key(names: &[&str]) -> Digest {
    let mut h = blake3::Hasher::new();
    for name in names {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::scan_text;

    #[test]
    fn selection_requires_matching_inputs_and_complete_frames() {
        let dir = std::env::temp_dir().join(format!("forge-pruned-test-{}", std::process::id()));
        let loc = Location::new(&dir, "deps", "app", "compiler".as_ref());
        let names = ["main", "answer"];
        let roots = root_key(&names);
        let path = PathBuf::from("answer.forge-lto");
        let ir = "func @answer() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n";
        let scan = scan_text(&path, format!("{} 1 0 3\nanswer\n{ir}", super::super::MAGIC), false).unwrap();
        let super::super::ScanPayload::Text { text, ir: ir_off } = &scan.payload else { unreachable!() };
        let block = Packer::new().block_text(&text[..*ir_off], scan.private.len(), scan.asm_syms.len(), scan.level, scan.opt_size, ir).unwrap();
        let one_block = Packer(AtomicUsize::new(8 + block.len()));
        assert!(one_block.block_text(&text[..*ir_off], scan.private.len(), scan.asm_syms.len(), scan.level, scan.opt_size, ir).is_some());
        assert!(one_block.block_text(&text[..*ir_off], scan.private.len(), scan.asm_syms.len(), scan.level, scan.opt_size, ir).is_none());
        loc.write(roots, vec![block]);
        let snapshot = loc.read(1).unwrap();
        assert_eq!(snapshot.roots, roots);
        assert_ne!(snapshot.roots, root_key(&["main", "unused"]));
        let loaded = snapshot.parse(std::slice::from_ref(&path)).unwrap();
        assert_eq!(loaded[0].module.to_string(), forge_ir::parse::parse_module(ir).unwrap().to_string());
        assert_eq!(loaded[0].private, ["answer"]);
        assert_eq!(loaded[0].level, 3);
        assert!(loc.read(2).is_none());
        assert!(loc.read(0).is_none());

        let other = Location::new(&dir, "other-deps", "app", "compiler".as_ref());
        std::fs::create_dir_all(other.path.parent().unwrap()).unwrap();
        std::fs::copy(&loc.path, &other.path).unwrap();
        assert!(other.read(1).is_none());
        let mut damaged = std::fs::read(&loc.path).unwrap();
        damaged[64] ^= 1;
        std::fs::write(&loc.path, &damaged).unwrap();
        assert!(loc.read(1).is_none());
        std::fs::write(&loc.path, &damaged[..64]).unwrap();
        assert!(loc.read(1).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn make_text_block(name: &str, ret: i64, level: u8) -> (PathBuf, String, Vec<u8>) {
        let path = PathBuf::from(format!("{name}.forge-lto"));
        let ir = format!("func @{name}() -> i64 export {{\nblock0:\n  v0 = iconst.i64 {ret}\n  return v0\n}}\n");
        let scan = scan_text(&path, format!("{} 1 0 {level}\n{name}\n{ir}", super::super::MAGIC), false).unwrap();
        let super::super::ScanPayload::Text { text, ir: ir_off } = &scan.payload else { unreachable!() };
        let block = Packer::new()
            .block_text(&text[..*ir_off], scan.private.len(), scan.asm_syms.len(), scan.level, scan.opt_size, &ir)
            .unwrap();
        (path, ir, block)
    }

    fn reference_snapshot_bytes(key: Digest, roots: Digest, blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&key);
        payload.extend_from_slice(&roots);
        for block in blocks {
            payload.extend_from_slice(&(block.len() as u64).to_le_bytes());
            payload.extend_from_slice(block);
        }
        let digest = blake3::hash(&payload);
        payload.extend_from_slice(digest.as_bytes());
        payload
    }

    fn list_dir(dir: &Path) -> Vec<PathBuf> {
        match std::fs::read_dir(dir) {
            Ok(rd) => rd.map(|e| e.unwrap().path()).collect(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(err) => panic!("read_dir failed: {err}"),
        }
    }

    #[test]
    fn streamed_snapshot_is_byte_identical_and_roundtrips() {
        let dir = std::env::temp_dir().join(format!("forge-pruned-stream-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (p0, ir0, b0) = make_text_block("alpha", 11, 2);
        let (p1, ir1, b1) = make_text_block("beta", 22, 3);
        let (p2, ir2, b2) = make_text_block("gamma", 33, 1);
        let blocks = vec![b0, b1, b2];
        let paths = [p0, p1, p2];
        let roots = root_key(&["main", "alpha", "beta", "gamma"]);

        // Direct write streams through TempWriter without an intermediate payload Vec.
        let loc_direct = Location::new(&dir, "deps-direct", "app", "compiler".as_ref());
        let expected_direct = reference_snapshot_bytes(loc_direct.key, roots, &blocks);
        loc_direct.write(roots, blocks.clone());
        assert_eq!(std::fs::read(&loc_direct.path).unwrap(), expected_direct);
        assert_eq!(list_dir(loc_direct.path.parent().unwrap()), vec![loc_direct.path.clone()]);
        let snap_direct = loc_direct.read(3).unwrap();
        assert_eq!(snap_direct.roots, roots);
        let loaded_direct = snap_direct.parse(&paths).unwrap();
        for (loaded, expected_ir) in loaded_direct.iter().zip([&ir0, &ir1, &ir2]) {
            assert_eq!(loaded.module.to_string(), forge_ir::parse::parse_module(expected_ir).unwrap().to_string());
        }

        // Concurrent StreamWriter receiving blocks out of order produces byte-identical output.
        let loc_stream = Location::new(&dir, "deps-stream", "app", "compiler".as_ref());
        let expected_stream = reference_snapshot_bytes(loc_stream.key, roots, &blocks);
        let stream = loc_stream.begin(roots, 3).unwrap();
        stream.push(2, Some(blocks[2].clone()));
        stream.push(0, Some(blocks[0].clone()));
        stream.push(1, Some(blocks[1].clone()));
        assert!(stream.finish());
        assert_eq!(std::fs::read(&loc_stream.path).unwrap(), expected_stream);
        assert_eq!(list_dir(loc_stream.path.parent().unwrap()), vec![loc_stream.path.clone()]);
        let snap_stream = loc_stream.read(3).unwrap();
        assert_eq!(snap_stream.roots, roots);
        let loaded_stream = snap_stream.parse(&paths).unwrap();
        for (loaded, expected_ir) in loaded_stream.iter().zip([&ir0, &ir1, &ir2]) {
            assert_eq!(loaded.module.to_string(), forge_ir::parse::parse_module(expected_ir).unwrap().to_string());
        }

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exceeding_max_packed_aborts_cleanly_without_stray_temp_files() {
        let dir = std::env::temp_dir().join(format!("forge-pruned-cap-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (_, _, b0) = make_text_block("one", 1, 2);
        let (_, _, b1) = make_text_block("two", 2, 2);
        let roots = root_key(&["main", "one"]);
        let other_roots = root_key(&["main", "two"]);

        // Pre-existing valid snapshot must stay intact when a write exceeds MAX_PACKED.
        let loc = Location::new(&dir, "deps-existing", "app", "compiler".as_ref());
        loc.write(roots, vec![b0.clone()]);
        let original = std::fs::read(&loc.path).unwrap();
        // One byte over MAX_PACKED (ENVELOPE + 8 + payload == MAX_PACKED + 1).
        let oversized = vec![0u8; MAX_PACKED - ENVELOPE - 7];
        loc.write(other_roots, vec![oversized]);
        assert_eq!(std::fs::read(&loc.path).unwrap(), original);
        assert_eq!(list_dir(loc.path.parent().unwrap()), vec![loc.path.clone()]);

        // Streaming cap exceed after writing block 0 must abort and remove its temp file.
        let loc_mid = Location::new(&dir, "deps-mid-cap", "app", "compiler".as_ref());
        let exact_cap = ENVELOPE + (8 + b0.len()) + (8 + b1.len());
        let stream = loc_mid.begin_with_max_packed(roots, 2, exact_cap - 1).unwrap();
        stream.push(0, Some(b0.clone()));
        stream.push(1, Some(b1.clone()));
        assert!(!stream.finish());
        assert!(!loc_mid.path.exists());
        assert!(list_dir(loc_mid.path.parent().unwrap()).is_empty());

        // Real MAX_PACKED cap enforced during streaming before writing an oversized block.
        let loc_real = Location::new(&dir, "deps-real-cap", "app", "compiler".as_ref());
        let stream = loc_real.begin(roots, 2).unwrap();
        stream.push(0, Some(b0.clone()));
        stream.push(1, Some(vec![0u8; MAX_PACKED - ENVELOPE]));
        assert!(!stream.finish());
        assert!(!loc_real.path.exists());
        assert!(list_dir(loc_real.path.parent().unwrap()).is_empty());

        // Exact cap boundary succeeds cleanly.
        let loc_exact = Location::new(&dir, "deps-exact-cap", "app", "compiler".as_ref());
        let stream = loc_exact.begin_with_max_packed(roots, 2, exact_cap).unwrap();
        stream.push(0, Some(b0.clone()));
        stream.push(1, Some(b1));
        assert!(stream.finish());
        assert!(loc_exact.read(2).is_some());
        assert_eq!(list_dir(loc_exact.path.parent().unwrap()), vec![loc_exact.path.clone()]);

        // Explicit None push and unfinished drop both remove temp files immediately.
        let loc_none = Location::new(&dir, "deps-none", "app", "compiler".as_ref());
        let stream = loc_none.begin(roots, 2).unwrap();
        stream.push(0, Some(b0.clone()));
        stream.push(1, None);
        assert!(list_dir(loc_none.path.parent().unwrap()).is_empty());
        assert!(!stream.finish());
        assert!(list_dir(loc_none.path.parent().unwrap()).is_empty());

        let loc_drop = Location::new(&dir, "deps-drop", "app", "compiler".as_ref());
        {
            let stream = loc_drop.begin(roots, 2).unwrap();
            stream.push(0, Some(b0));
        }
        assert!(!loc_drop.path.exists());
        assert!(list_dir(loc_drop.path.parent().unwrap()).is_empty());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_publish_preserves_valid_snapshots() {
        let dir = std::env::temp_dir().join(format!("forge-pruned-concurrent-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let loc = Location::new(&dir, "deps-concurrent", "app", "compiler".as_ref());
        let (path_a, ir_a, block_a) = make_text_block("worker_a", 101, 2);
        let (_, ir_b, block_b) = make_text_block("worker_b", 202, 3);
        let roots_a = root_key(&["main", "worker_a"]);
        let roots_b = root_key(&["main", "worker_b"]);
        let parsed_a = forge_ir::parse::parse_module(&ir_a).unwrap().to_string();
        let parsed_b = forge_ir::parse::parse_module(&ir_b).unwrap().to_string();

        // Seed an initial valid snapshot so concurrent readers always observe a valid generation.
        loc.write(roots_a, vec![block_a.clone()]);

        let published = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for tid in 0..6usize {
                let loc = &loc;
                let block_a = &block_a;
                let block_b = &block_b;
                let published = &published;
                scope.spawn(move || {
                    for iter in 0..20usize {
                        if (tid + iter).is_multiple_of(5) {
                            // Aborted writer must never corrupt or remove the published snapshot.
                            let stream = loc.begin(roots_a, 2).unwrap();
                            stream.push(0, Some(block_a.clone()));
                            drop(stream);
                            continue;
                        }
                        let (roots, block) = if (tid + iter).is_multiple_of(2) {
                            (roots_a, block_a)
                        } else {
                            (roots_b, block_b)
                        };
                        let stream = loc.begin(roots, 1).unwrap();
                        stream.push(0, Some(block.clone()));
                        let ok = stream.finish();
                        #[cfg(unix)]
                        assert!(ok, "atomic rename on unix must succeed");
                        if ok {
                            published.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            for _ in 0..2usize {
                let loc = &loc;
                let path = &path_a;
                let parsed_a = &parsed_a;
                let parsed_b = &parsed_b;
                scope.spawn(move || {
                    for _ in 0..60 {
                        let snap = match loc.read(1) {
                            Some(snap) => snap,
                            None => {
                                #[cfg(unix)]
                                panic!("atomic rename must always expose a valid snapshot");
                                #[cfg(not(unix))]
                                continue;
                            }
                        };
                        assert!(snap.roots == roots_a || snap.roots == roots_b);
                        let loaded = snap.parse(std::slice::from_ref(path)).unwrap();
                        let expected = if snap.roots == roots_a { parsed_a } else { parsed_b };
                        assert_eq!(loaded[0].module.to_string(), *expected);
                    }
                });
            }
        });
        assert!(published.load(Ordering::Relaxed) > 0);

        // Final directory has only the published snapshot and zero stray temp files.
        assert_eq!(list_dir(loc.path.parent().unwrap()), vec![loc.path.clone()]);
        assert!(loc.read(1).is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
