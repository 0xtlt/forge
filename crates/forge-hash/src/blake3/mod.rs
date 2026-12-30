//! BLAKE3 in its three domains, with an incremental binary tree and XOF.
use crate::{Digest, IV};

mod compress;
use compress::Backend;

type Cv = [u32; 8];
type Block = [u32; 16];
const CHUNK: usize = 1024;
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;
const KEYED_HASH: u32 = 16;
const DERIVE_KEY_CONTEXT: u32 = 32;
const DERIVE_KEY_MATERIAL: u32 = 64;

#[inline(always)]
fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    debug_assert_eq!(bytes.len(), N * 4);
    core::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

#[inline(always)]
fn bytes<const N: usize>(words: &[u32]) -> [u8; N] {
    debug_assert_eq!(words.len() * 4, N);
    let mut out = [0; N];
    for (dest, word) in out.chunks_exact_mut(4).zip(words) {
        dest.copy_from_slice(&word.to_le_bytes());
    }
    out
}

// Keep the final compression input, since only a root uses the XOF
// counter and ROOT flag. A chaining value alone cannot produce that output.
#[derive(Clone)]
struct Output {
    cv: Cv,
    block: Block,
    counter: u64,
    len: u32,
    flags: u32,
}

impl Output {
    #[inline]
    fn parent(key: Cv, flags: u32, left: Cv, right: Cv) -> Self {
        let mut block = [0; 16];
        block[..8].copy_from_slice(&left);
        block[8..].copy_from_slice(&right);
        Self {
            cv: key,
            block,
            counter: 0,
            len: 64,
            flags: flags | PARENT,
        }
    }

    #[inline]
    fn chaining_value(&self, backend: Backend) -> Cv {
        backend.compress(&self.cv, &self.block, self.counter, self.len, self.flags)[..8]
            .try_into()
            .unwrap()
    }

    #[inline]
    fn root_block(&self, backend: Backend, counter: u64) -> Block {
        backend.compress(&self.cv, &self.block, counter, self.len, self.flags | ROOT)
    }

    #[inline]
    fn digest(&self, backend: Backend) -> Digest {
        Digest(bytes(&self.root_block(backend, 0)[..8]))
    }
}

#[inline]
fn chunk_output(backend: Backend, key: Cv, flags: u32, counter: u64, mut data: &[u8]) -> Output {
    debug_assert!(data.len() <= CHUNK);
    let mut cv = key;
    let mut block_flags = flags | CHUNK_START;
    while data.len() > 64 {
        let block = words(&data[..64]);
        cv = backend.compress(&cv, &block, counter, 64, block_flags)[..8]
            .try_into()
            .unwrap();
        block_flags = flags;
        data = &data[64..];
    }
    let block = if data.len() == 64 {
        words(data)
    } else {
        let mut padded = [0; 64];
        padded[..data.len()].copy_from_slice(data);
        words(&padded)
    };
    Output {
        cv,
        block,
        counter,
        len: data.len() as u32,
        flags: block_flags | CHUNK_END,
    }
}

/// An incremental BLAKE3 hasher. It buffers at most one 1024-byte chunk
/// and a fixed stack of chaining values. Finalizing leaves the state intact.
#[derive(Clone)]
pub struct Blake3 {
    key: Cv,
    flags: u32,
    backend: Backend,
    buf: [u8; CHUNK],
    used: usize,
    chunks: u64,
    // At most 2^54 chunks for an input shorter than 2^64 bytes.
    stack: [Cv; 54],
    depth: usize,
}

impl Default for Blake3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3 {
    /// Start an unkeyed hash.
    pub fn new() -> Self {
        Self::start(IV, 0, Backend::detect())
    }

    /// Start a keyed hash with a 32-byte key.
    pub fn new_keyed(key: &[u8; 32]) -> Self {
        Self::start(words(key), KEYED_HASH, Backend::detect())
    }

    /// Derive a subkey. Use a distinct, fixed context per application and
    /// purpose. Supply high-entropy key material through [`Self::update`].
    pub fn new_derive_key(context: &str) -> Self {
        let backend = Backend::detect();
        Self::start(context_key(backend, context), DERIVE_KEY_MATERIAL, backend)
    }

    fn start(key: Cv, flags: u32, backend: Backend) -> Self {
        Self {
            key,
            flags,
            backend,
            buf: [0; CHUNK],
            used: 0,
            chunks: 0,
            stack: [[0; 8]; 54],
            depth: 0,
        }
    }

    // Merge equal-sized subtrees like carries in a binary counter. Defer
    // this until the *next* input arrives so that even an exact SIMD batch
    // retains both children of what might be the root.
    #[inline]
    fn merge(&mut self) {
        let target = self.chunks.count_ones() as usize;
        while self.depth > target {
            let i = self.depth - 2;
            let parent = Output::parent(self.key, self.flags, self.stack[i], self.stack[i + 1]);
            self.stack[i] = parent.chaining_value(self.backend);
            self.depth -= 1;
        }
    }

    #[inline]
    fn push(&mut self, cv: Cv, width: u64) {
        debug_assert_eq!(self.chunks % width, 0);
        self.merge();
        self.stack[self.depth] = cv;
        self.depth += 1;
        self.chunks += width;
    }

    /// Append input. The maximum message length is 2^64 - 1 bytes.
    pub fn update(&mut self, mut data: &[u8]) -> &mut Self {
        if data.is_empty() {
            return self;
        }
        let total = self.chunks * CHUNK as u64 + self.used as u64;
        assert!(
            total.checked_add(data.len() as u64).is_some(),
            "BLAKE3 input too long"
        );
        if self.used != 0 {
            let n = (CHUNK - self.used).min(data.len());
            self.buf[self.used..self.used + n].copy_from_slice(&data[..n]);
            self.used += n;
            data = &data[n..];
            if data.is_empty() {
                return self;
            }
            let full = chunk_output(self.backend, self.key, self.flags, self.chunks, &self.buf);
            self.push(full.chaining_value(self.backend), 1);
            self.used = 0;
        }
        while data.len() > CHUNK {
            let mut cvs = [[0; 8]; 8];
            let (lanes, width) =
                self.backend
                    .chunks(&self.key, self.flags, self.chunks, data, &mut cvs);
            if lanes == 0 {
                let chunk = chunk_output(
                    self.backend,
                    self.key,
                    self.flags,
                    self.chunks,
                    &data[..CHUNK],
                );
                self.push(chunk.chaining_value(self.backend), 1);
                data = &data[CHUNK..];
            } else {
                for &cv in &cvs[..lanes] {
                    self.push(cv, width as u64);
                }
                data = &data[lanes * width * CHUNK..];
            }
        }
        if !data.is_empty() {
            self.merge();
            self.buf[..data.len()].copy_from_slice(data);
            self.used = data.len();
        }
        self
    }

    fn root(&self) -> Output {
        let mut stack = &self.stack[..self.depth];
        let mut output = if self.used != 0 || self.chunks == 0 {
            chunk_output(
                self.backend,
                self.key,
                self.flags,
                self.chunks,
                &self.buf[..self.used],
            )
        } else {
            // A full parallel batch ends with at least two unmerged CVs.
            let (rest, pair) = stack.split_at(stack.len() - 2);
            stack = rest;
            Output::parent(self.key, self.flags, pair[0], pair[1])
        };
        for &left in stack.iter().rev() {
            output = Output::parent(
                self.key,
                self.flags,
                left,
                output.chaining_value(self.backend),
            );
        }
        output
    }

    /// Return the default 32-byte digest.
    pub fn finalize(&self) -> Digest {
        self.root().digest(self.backend)
    }

    /// Write as many bytes of root output as requested, starting at zero.
    pub fn finalize_xof(&self, out: &mut [u8]) {
        self.output_reader().fill(out);
    }

    /// Read arbitrarily sized portions of the same extendable output.
    pub fn output_reader(&self) -> OutputReader {
        OutputReader {
            root: self.root(),
            backend: self.backend,
            position: 0,
            block: [0; 64],
        }
    }
}

/// A cursor over BLAKE3's extendable output. Obtain one from
/// [`Blake3::output_reader`].
#[derive(Clone)]
pub struct OutputReader {
    root: Output,
    backend: Backend,
    position: u64,
    block: [u8; 64],
}

impl OutputReader {
    /// Fill `out` and advance the cursor. The output limit is 2^64 - 1 bytes.
    pub fn fill(&mut self, mut out: &mut [u8]) {
        let end = self
            .position
            .checked_add(out.len() as u64)
            .expect("BLAKE3 output too long");
        while !out.is_empty() {
            let offset = self.position as usize % 64;
            if offset == 0 {
                self.block = bytes(&self.root.root_block(self.backend, self.position / 64));
            }
            let n = (64 - offset).min(out.len());
            out[..n].copy_from_slice(&self.block[offset..offset + n]);
            self.position += n as u64;
            out = &mut out[n..];
        }
        debug_assert_eq!(self.position, end);
    }
}

#[inline]
fn hash(backend: Backend, key: Cv, flags: u32, data: &[u8]) -> Digest {
    // Short inputs need neither the CV stack nor a copy of the input.
    if data.len() <= CHUNK {
        return chunk_output(backend, key, flags, 0, data).digest(backend);
    }
    Blake3::start(key, flags, backend).update(data).finalize()
}

/// Compute a BLAKE3 digest.
#[inline]
pub fn blake3(data: &[u8]) -> Digest {
    hash(Backend::detect(), IV, 0, data)
}

/// Compute a keyed BLAKE3 digest.
#[inline]
pub fn blake3_keyed(key: &[u8; 32], data: &[u8]) -> Digest {
    hash(Backend::detect(), words(key), KEYED_HASH, data)
}

fn context_key(backend: Backend, context: &str) -> Cv {
    let digest = hash(backend, IV, DERIVE_KEY_CONTEXT, context.as_bytes());
    words(digest.as_bytes())
}

/// Derive a 32-byte subkey from high-entropy key material and a
/// purpose-specific context string. Unsuitable for hashing passwords.
pub fn blake3_derive_key(context: &str, material: &[u8]) -> [u8; 32] {
    let backend = Backend::detect();
    hash(
        backend,
        context_key(backend, context),
        DERIVE_KEY_MATERIAL,
        material,
    )
    .into_bytes()
}
