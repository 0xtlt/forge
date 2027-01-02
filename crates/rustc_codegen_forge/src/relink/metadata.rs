//! Pinned to rustc_metadata/src/rmeta/{mod,encoder,table}. Read which tables
//! the encoder filled for which definitions, and compare the values from the
//! compiler itself. Offsets and numbers in the file depend on private items.

use super::observed::{Walk, short};
use rustc_data_structures::fx::FxHashMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputType;
use rustc_span::BytePos;

pub(super) mod sites;

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let start = self.pos;
        self.pos = start.checked_add(n)?;
        self.data.get(start..self.pos)
    }

    fn number(&mut self) -> Option<usize> {
        let mut n = 0;
        for shift in (0..usize::BITS - 6).step_by(7) {
            let byte = self.take(1)?[0];
            n |= usize::from(byte & 127) << shift;
            if byte < 128 {
                return Some(n);
            }
        }
        None
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let n = self.number()?;
        let value = self.take(n)?;
        (self.take(1)? == [0xc1]).then_some(value)
    }

    fn array(&mut self, last: &mut usize, root: usize) -> Option<usize> {
        let n = self.number()?;
        if n != 0 {
            let distance = self.number()?;
            *last = if *last == 0 {
                root.checked_sub(distance)?
            } else {
                last.checked_add(distance)?
            };
        }
        Some(n)
    }

    fn table(&mut self, last: &mut usize) -> Option<Table<'a>> {
        let tag = self.number()?;
        let width = tag >> 1;
        let len = self.number()?;
        *last = last.checked_add(self.number()?)?;
        if len > self.data.len() || width > 16 {
            return None;
        }
        let mut r = Reader {
            data: self.data,
            pos: *last,
        };
        let mut count = len;
        let index = if tag & 1 != 0 {
            let blocks = r.take(12 * len.div_ceil(64))?;
            count = 0;
            for block in blocks.as_chunks::<12>().0 {
                if little(&block[8..])? != count {
                    return None;
                }
                count += little(&block[..8])?.count_ones() as usize;
            }
            blocks
        } else {
            &[]
        };
        let values = r.take(count.checked_mul(width)?)?;
        Some(Table {
            len,
            width,
            index,
            values,
        })
    }
}

pub(super) struct Table<'a> {
    len: usize,
    width: usize,
    index: &'a [u8],
    values: &'a [u8],
}

impl<'a> Table<'a> {
    /// The entry of one definition, unless it is empty.
    pub(super) fn get(&self, i: usize) -> Option<&'a [u8]> {
        let at = if i >= self.len {
            return None;
        } else if self.index.is_empty() {
            i
        } else {
            let block = &self.index[12 * (i / 64)..][..12];
            let bits = u64::from_le_bytes(block[..8].try_into().ok()?);
            if bits & (1 << (i % 64)) == 0 {
                return None;
            }
            little(&block[8..])? + (bits & ((1 << (i % 64)) - 1)).count_ones() as usize
        };
        let value = self.values.get(at * self.width..)?.get(..self.width)?;
        value.iter().any(|&b| b != 0).then_some(value)
    }

    fn slots(&self, mut visit: impl FnMut(usize, &[u8]) -> Option<()>) -> Option<()> {
        let mut values = self.values;
        for i in 0..self.len {
            if !self.index.is_empty()
                && self.index[12 * (i / 64) + i % 64 / 8] & (1 << (i % 8)) == 0
            {
                continue;
            }
            let (value, rest) = values.split_at_checked(self.width)?;
            values = rest;
            if value.iter().any(|&b| b != 0) {
                visit(i, value)?;
            }
        }
        values.is_empty().then_some(())
    }
}

pub(super) fn little(bytes: &[u8]) -> Option<usize> {
    let mut buf = [0; size_of::<usize>()];
    buf.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(usize::from_le_bytes(buf))
}

fn field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Header and dependencies, definitions, exported MIR and macros, exported
/// symbols, fresh dependencies. Order also identifies a miss. Then the shared
/// generic instances. The first byte tells whether the metadata is older than
/// the sources: such a proof can confirm a previous one, not replace it.
///
/// With per-item comparison, also a map, with the numbers of items and macro
/// calls.
pub(super) fn interface(tcx: TyCtxt<'_>) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let options = &tcx.sess.opts.unstable_opts;
    if options.incremental_ignore_spans || options.debug_info_type_line_numbers {
        return None;
    }
    let path = tcx.output_filenames(()).path(OutputType::Metadata);
    let data = &std::fs::read(path.as_path()).ok()?[..];
    let mut r = Reader { data, pos: 40 };
    if data.get(..8)? != b"rust\0\0\0\x0c"
        || r.string()? != b"rustc 1.102.0-nightly (8eb778d04 2026-11-12)"
    {
        return None;
    }
    let root = little(data.get(8..16)?)?;
    r.pos = root;
    if r.number()? != 0 {
        return None;
    }
    r.string()?;
    match r.number()? {
        0 => {
            r.string()?;
        }
        1 | 2 => {
            r.number()?;
        }
        _ => return None,
    }
    if r.take(2)? != [0, 0] {
        return None;
    }
    r.take(8)?;
    if r.number()? == 1 {
        r.take(1)?;
    }
    r.take(6)?;
    let flags = data.get(root..r.pos)?;
    let mut last = 0;
    let mut arrays = [(0, 0); 22];
    for (i, entry) in arrays[..17].iter_mut().enumerate() {
        let n = r.array(&mut last, root)?;
        *entry = (last, n);
        // Externally implementable items, dylib formats, library features,
        // stability implications and impls for foreign types are only used by
        // the standard library and dylibs.
        if n != 0 && matches!(i, 0 | 2..=4 | 15) {
            return None;
        }
    }
    if r.number()? != 0 {
        return None;
    } // proc macros
    let tables = (0..82)
        .map(|_| r.table(&mut last))
        .collect::<Option<Vec<_>>>()?;
    let mut by_hash: FxHashMap<_, _> = tcx
        .iter_local_def_id()
        .map(|id| {
            (
                tcx.def_path_hash(id.to_def_id()).local_hash().as_u64() as usize,
                id,
            )
        })
        .collect();
    let numbers = super::numbers::active();
    let mut ids = Vec::new();
    tables[4].slots(|idx, value| {
        let hash = little(value)?;
        if idx != ids.len() {
            return None;
        }
        ids.push(by_hash.remove(&hash)?);
        Some(())
    })?;
    if ids.len() != tables[4].len || numbers.is_some() && !by_hash.is_empty() {
        return None;
    }
    for (i, entry) in arrays[17..].iter_mut().enumerate() {
        // Visualizers, exportable items and their order, exported symbols.
        let n = r.array(&mut last, root)?;
        *entry = (last, n);
        if n != 0 && matches!(i, 1 | 2) {
            return None;
        }
    }
    let contexts = r.table(&mut last)?;
    let expansions = r.table(&mut last)?;
    let hashes = r.table(&mut last)?;
    last = last.checked_add(r.number()?)?; // path hash map
    let files = r.table(&mut last)?;
    let (fresh_sources, places, files) = written_from_these_sources(tcx, data, &files)?;
    let old = !fresh_sources;
    // Command line options: the configuration of the unit covers them.
    r.array(&mut last, root)?;
    r.array(&mut last, root)?;

    let mut header = blake3::Hasher::new();
    field(&mut header, flags);
    field(&mut header, data.get(r.pos..)?);
    // Verification compiles against fresh dependencies. Keep what that
    // changes, their hashes, out of the other parts.
    let mut fresh = blake3::Hasher::new();
    for &krate in tcx.crates(()) {
        field(&mut header, tcx.crate_name(krate).as_str().as_bytes());
        header.update(&tcx.stable_crate_id(krate).as_u64().to_le_bytes());
        header.update(&[
            tcx.crate_dep_kind(krate) as u8,
            tcx.is_private_dep(krate).into(),
        ]);
        fresh.update(&tcx.crate_hash(krate).as_u128().to_le_bytes());
        let host = tcx.crate_host_hash(krate).map(|hash| hash.as_u128());
        header.update(&[host.is_some().into()]);
        header.update(&host.unwrap_or_default().to_le_bytes());
    }
    let proof = Walk::new(tcx, &tables, &ids, numbers.is_some().then_some(places)).prove()?;
    let map = match &numbers {
        Some(lineage) if !old => {
            let hygiene = [&contexts, &expansions, &hashes];
            let sites = sites::find(tcx, data, &ids, &tables, &arrays, hygiene)?;
            super::reads::sites(sites);
            let mut numbers: Vec<_> = ids
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    [
                        tcx.def_path_hash(id.to_def_id()).local_hash().as_u64(),
                        i as u64,
                    ]
                })
                .collect();
            hashes.slots(|i, at| {
                let hash = data.get(little(at)?..)?.get(8..16)?;
                numbers.push([little(hash)? as u64, i as u64]);
                Some(())
            })?;
            numbers.sort_unstable();
            Some(super::map::write(
                tcx,
                *lineage,
                header.clone().finalize().as_bytes(),
                &files,
                &proof,
                numbers,
            ))
        }
        _ => None,
    };
    let parts = [
        *header.finalize().as_bytes(),
        proof.definitions,
        proof.bodies,
        proof.symbols,
        *fresh.finalize().as_bytes(),
    ];
    let proof = [
        &[old.into()],
        parts.as_flattened(),
        proof.instances.as_flattened(),
    ]
    .concat();
    Some((proof, map))
}

// Incremental rustc keeps the metadata file after an edit which its hash does
// not see: a comment, or a column whose hash collides. The locations in the
// file are then not proven to be the ones in this session. Dependents refer
// to the files by their place in the table, so return those, and a digest of
// each file.
fn written_from_these_sources(
    tcx: TyCtxt<'_>,
    data: &[u8],
    files: &Table<'_>,
) -> Option<(bool, FxHashMap<BytePos, u32>, Vec<u64>)> {
    let mut sources = FxHashMap::default();
    for source in tcx.sess.source_map().files().iter() {
        if !source.is_imported()
            && let rustc_span::FileName::Real(name) = &source.name
        {
            let path = name.path(rustc_span::RemapPathScopeComponents::DEBUGINFO);
            let key = path.as_os_str().as_encoded_bytes().to_owned();
            if sources
                .insert(key, (source.src_hash, source.start_pos))
                .is_some()
            {
                return None;
            }
        }
    }
    let mut same = true;
    let mut places = FxHashMap::default();
    let mut digests = Vec::new();
    files.slots(|index, value| {
        let mut file = Reader {
            data,
            pos: little(value)?,
        };
        if file.take(2)? != [0, 0] {
            return None;
        }
        let name = file.string()?;
        let (expected, start) = sources.remove(name)?;
        places.insert(start, index as u32);
        let mut digest = blake3::Hasher::new();
        field(&mut digest, name);
        file.string()?;
        file.string()?;
        file.take(1)?;
        if file.number()? != expected.kind as usize || file.number()? != 32 {
            return None;
        }
        let hash = file.take(32)?;
        same &= hash.starts_with(expected.hash_bytes());
        digest.update(hash);
        digests.push(short(*digest.finalize().as_bytes()));
        (digests.len() == index + 1).then_some(())
    })?;
    Some((same, places, digests))
}
