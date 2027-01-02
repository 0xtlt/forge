//! What a crate used of every crate below it, and whether that is still so.
//!
//! The backend writes one digest per property of each public or otherwise
//! observable item (the map, `relink/map.rs`), and what rustc asked about
//! items of other crates while it compiled this one (`relink/reads.rs`). If
//! everything asked about is unchanged, so are the objects and the metadata,
//! except for the crate hashes and item numbers of its dependencies.

use super::{State, directory, meta_stamp, metadata, restamp, stamp};
use crate::wrapper::{self, Ctx};
use crate::{hash, size};
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

const MAP: &[u8] = b"forgemp5";
const READS: &[u8] = b"forgerd4";

// The bits of a read, as in `relink/reads.rs`. The first four are columns of
// the map's table of items.
const COLUMNS: u32 = 4;
const INHERENT: u64 = 16;
const IMPLS: u64 = 32;
const WHOLE: u64 = 64;

struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(taken)
    }

    fn word(&mut self) -> Option<u64> {
        Some(word(self.take(8)?, 0))
    }

    fn count(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }

    fn table<const N: usize>(&mut self) -> Option<&'a [[u8; N]]> {
        let bytes = self.count()?.checked_mul(N)?;
        Some(self.take(bytes)?.as_chunks().0)
    }
}

fn word(row: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(row[i * 8..][..8].try_into().unwrap())
}

fn find<const N: usize>(table: &[[u8; N]], key: u64) -> Option<&[u8; N]> {
    let at = table.binary_search_by_key(&key, |row| word(row, 0)).ok()?;
    Some(&table[at])
}

/// As in `relink/map.rs`.
pub(super) fn name(name: &[u8]) -> u64 {
    word(blake3::hash(name).as_bytes(), 0).max(1)
}

struct Map<'a> {
    content: &'a [u8],
    // The lineage and what applies to the whole crate.
    shared: &'a [u8],
    // Names in its macros resolve where they were written.
    transparent: bool,
    items: &'a [[u8; 40]],
    names: &'a [[u8; 24]],
    inherent: &'a [[u8; 24]],
    impls: &'a [[u8; 40]],
    exports: &'a [[u8; 8]],
    // Everything above, excluding the physical numbers used for translation.
    interface: &'a [u8],
    numbers: &'a [[u8; 16]],
}

impl<'a> Map<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        let mut input = Input(bytes.strip_prefix(MAP)?);
        let map = Self {
            content: input.take(16)?,
            shared: input.take(24)?,
            transparent: input.take(1)?[0] != 0,
            items: input.table()?,
            names: input.table()?,
            inherent: input.table()?,
            impls: input.table()?,
            exports: input.table()?,
            interface: &bytes[MAP.len() + 16..bytes.len() - input.0.len()],
            numbers: input.table()?,
        };
        input.0.is_empty().then_some(map)
    }
}

struct Upstream<'a> {
    krate: u64,
    svh: u128,
    path: &'a str,
    items: &'a [[u8; 16]],
    /// The hash, position and number of each of its items in this metadata, or
    /// `None` if it had no map then.
    sites: Option<&'a [[u8; 16]]>,
}

struct Reads<'a> {
    everything: bool,
    crates: Vec<Upstream<'a>>,
    // Where each of them is in `crates`.
    index: HashMap<u64, usize>,
    names: &'a [[u8; 8]],
    globs: &'a [[u8; 16]],
    scopes: &'a [[u8; 16]],
}

impl<'a> Reads<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        let mut input = Input(bytes.strip_prefix(READS)?);
        let everything = input.take(1)?[0] != 0;
        let count = input.count()?;
        let mut crates = Vec::new();
        for _ in 0..count {
            let krate = input.word()?;
            let svh = u128::from_le_bytes(input.take(16)?.try_into().ok()?);
            let len = input.count()?;
            crates.push(Upstream {
                krate,
                svh,
                path: std::str::from_utf8(input.take(len)?).ok()?,
                items: input.table()?,
                sites: match input.take(1)? {
                    [0] => None,
                    _ => Some(input.table()?),
                },
            });
        }
        let index = crates.iter().enumerate().map(|(i, up)| (up.krate, i));
        let reads = Self {
            everything,
            index: index.collect(),
            crates,
            names: input.table()?,
            globs: input.table()?,
            scopes: input.table()?,
        };
        input.0.is_empty().then_some(reads)
    }

    fn of(&self, krate: u64, item: u64) -> u64 {
        let krate = self.index.get(&krate).map(|&i| &self.crates[i]);
        krate
            .and_then(|up| find(up.items, item))
            .map_or(0, |row| word(row, 1))
    }

    /// Digests of everything in `map` that this crate could tell apart, in
    /// the order of `GROUPS`, or one of the whole interface.
    fn project(&self, up: &Upstream<'_>, map: &Map<'_>) -> Vec<u64> {
        self.groups(up, map)
            .unwrap_or_else(|| vec![name(map.interface)])
    }

    fn groups(&self, up: &Upstream<'_>, map: &Map<'_>) -> Option<Vec<u64>> {
        if self.everything || map.transparent {
            return None;
        }
        let mut items = blake3::Hasher::new();
        for read in up.items {
            let bits = word(read, 1);
            if bits & WHOLE != 0 {
                return None;
            }
            for column in (0..COLUMNS).filter(|column| bits & (1 << column) != 0) {
                let row = find(map.items, word(read, 0))?;
                let value = word(row, 1 + column as usize);
                // Asked about, but not something the map has a digest of.
                if value == 0 {
                    return None;
                }
                items.update(&value.to_le_bytes());
            }
        }
        let mut names = blake3::Hasher::new();
        let traits = name(b"all traits");
        for row in map.names {
            let (own, parent) = (word(row, 0), word(row, 1));
            let glob = |path: &[u8; 16]| word(path, 0) == up.krate && word(path, 1) == parent;
            if find(self.names, own).is_some()
                || self.globs.iter().any(glob)
                || own == traits && self.scopes.iter().any(glob)
            {
                names.update(row);
            }
        }
        let mut inherent = blake3::Hasher::new();
        for row in map.inherent {
            if find(self.names, word(row, 0)).is_some()
                && self.of(up.krate, word(row, 1)) & INHERENT != 0
            {
                inherent.update(row);
            }
        }
        let mut impls = blake3::Hasher::new();
        for row in map.impls {
            let this = (word(row, 2), word(row, 3));
            if self.of(word(row, 0), word(row, 1)) & IMPLS != 0
                && (this == (0, 0) || self.of(this.0, this.1) != 0)
            {
                impls.update(row);
            }
        }
        let short = |hasher: blake3::Hasher| word(hasher.finalize().as_bytes(), 0);
        let mut shared = blake3::Hasher::new();
        shared.update(map.shared);
        Some(vec![
            short(shared),
            short(items),
            short(names),
            short(inherent),
            short(impls),
        ])
    }
}

const GROUPS: [&str; 5] = [
    "crate attributes",
    "items",
    "names",
    "methods",
    "trait impls",
];

/// Everything a crate used of one crate below it, direct or not.
#[derive(Serialize, Deserialize)]
pub(super) struct Use {
    path: PathBuf,
    stamp: String,
    svh: u128,
    of: Used,
}

#[derive(Serialize, Deserialize)]
enum Used {
    Items {
        content: String,
        groups: Vec<u64>,
        exports: Vec<u64>,
    },
    // Without a map, any difference counts.
    Whole(String),
}

#[derive(Default)]
pub(super) struct Changes {
    pub hashes: Vec<(u128, u128)>,
    pub numbers: Vec<(usize, u32)>,
}

impl Changes {
    /// The same references can be patched again after further edits: their
    /// offsets and widths are unchanged. Otherwise compile instead.
    fn translate(&mut self, up: &Upstream<'_>, map: &Map<'_>) -> Option<()> {
        let width = |i: u64| (64 - i.leading_zeros()).max(1).div_ceil(7);
        for site in up.sites? {
            let number = word(find(map.numbers, word(site, 0))?, 1);
            let (at, before) = (word(site, 1) >> 32, word(site, 1) & 0xffff_ffff);
            if width(number) != width(before) {
                return None;
            }
            self.numbers.push((at as usize, number.try_into().ok()?));
        }
        Some(())
    }
}

// Ties the map to the metadata it describes, which Cargo deletes before each
// build and which therefore never keeps its stamp, and to the item numbers.
pub(super) fn announce(dir: &Path, meta: &Path, content: &str, check: bool) -> Option<()> {
    let [map, numbers] = ["map", "numbers"].map(|name| stamp(&dir.join(name)));
    let text = format!(
        "{}\n{content}\n{}\n{}",
        meta_stamp(meta, check)?,
        map?,
        numbers?
    );
    wrapper::write_artifact_record(&dir.join("map.stamp"), &text).ok()
}

/// What the map of this crate is, if it is about this metadata.
/// Without one, the map of the last metadata, if the next can have the same.
pub(super) fn content(dir: &Path, meta: Option<&Path>) -> Option<String> {
    let text = fs::read_to_string(dir.join("map.stamp")).ok()?;
    let mut lines = text.lines();
    let (of, content, map) = (lines.next()?, lines.next()?, lines.next()?);
    let known = match meta {
        Some(meta) => restamp(meta, of)? == of,
        None => stamp(&dir.join("numbers"))? == lines.next()?,
    };
    (known && stamp(&dir.join("map"))? == map).then(|| content.to_owned())
}

/// The content hash of a map just written by the backend.
pub(super) fn check(map: &Path) -> Option<String> {
    let bytes = fs::read(map).ok()?;
    let map = Map::parse(&bytes)?;
    let hash = blake3::hash(&bytes[MAP.len() + 16..]);
    (hash.as_bytes()[..16] == *map.content).then(|| hash::hex(map.content))
}

fn load(dir: &Path, content: &str) -> Option<Vec<u8>> {
    let bytes = fs::read(dir.join("map")).ok()?;
    (hash::hex(Map::parse(&bytes)?.content) == content).then_some(bytes)
}

pub(super) fn svh(meta: &Path) -> Option<u128> {
    let mut head = [0; metadata::SVH.end];
    fs::File::open(meta).ok()?.read_exact(&mut head).ok()?;
    Some(u128::from_le_bytes(head[metadata::SVH].try_into().ok()?))
}

fn identity(ctx: &Ctx, path: &Path, stamp: &str) -> String {
    path.extension()
        .filter(|ext| *ext == "rmeta")
        .and_then(|_| State::dependency(ctx, path, None))
        .map_or_else(|| stamp.to_owned(), |known| known.tracked)
}

/// `undefined`: the sorted hashes of the symbols its objects look for.
pub(super) fn capture(ctx: &Ctx, reads: &[u8], undefined: &[u64], check: bool) -> Option<Vec<Use>> {
    let reads = Reads::parse(reads)?;
    let one = |up: &Upstream<'_>| {
        let path = Path::new(up.path);
        let stamp = meta_stamp(path, check)?;
        let known = directory(path.parent()?)
            .and_then(|dir| content(&dir, Some(path)).map(|content| (dir, content)));
        let of = match known {
            Some((dir, content)) => {
                let bytes = load(&dir, &content)?;
                let map = Map::parse(&bytes)?;
                if svh(path)? != up.svh {
                    return None;
                }
                let exports = map.exports.iter().map(|row| word(row, 0));
                Used::Items {
                    groups: reads.project(up, &map),
                    exports: exports
                        .filter(|name| undefined.binary_search(name).is_ok())
                        .collect(),
                    content,
                }
            }
            None => Used::Whole(identity(ctx, path, &stamp)),
        };
        Some(Use {
            path: path.to_owned(),
            stamp,
            svh: up.svh,
            of,
        })
    };
    reads.crates.iter().map(one).collect()
}

/// Bring `uses` up to date with the crates they are of, or say what changed
/// for the one who uses them.
pub(super) fn compare(ctx: &Ctx, uses: &mut [Use], reads: &Path) -> Result<Changes, String> {
    let mut changes = Changes::default();
    let (bytes, parsed) = (OnceCell::new(), OnceCell::new());
    for (i, known) in uses.iter_mut().enumerate() {
        let krate = || wrapper::dylib_crate_name(&known.path);
        let now =
            restamp(&known.path, &known.stamp).ok_or_else(|| format!("{}: missing", krate()))?;
        if now == known.stamp {
            continue;
        }
        let dir = known.path.parent().and_then(directory);
        let current = dir
            .as_ref()
            .and_then(|dir| content(dir, Some(&known.path)).map(|content| (dir, content)));
        match (&mut known.of, current) {
            (
                Used::Items {
                    content,
                    groups,
                    exports,
                },
                Some((dir, current)),
            ) => {
                if *content != current {
                    let read = || fs::read(reads).unwrap_or_default();
                    let parse = || Reads::parse(bytes.get_or_init(read));
                    let reads = parsed.get_or_init(parse).as_ref();
                    let reads = reads.ok_or("unreadable reads")?;
                    let bytes = load(dir, &current).ok_or("unreadable item map")?;
                    let map = Map::parse(&bytes).ok_or("unreadable item map")?;
                    let up = reads.crates.get(i).ok_or("unreadable reads")?;
                    let new = reads.project(up, &map);
                    if new != *groups {
                        let what = if new.len() != groups.len() {
                            "an item it used or anything at all".to_owned()
                        } else if new.len() == 1 {
                            "anything at all".to_owned()
                        } else {
                            let parts = GROUPS.iter().zip(groups.iter().zip(&new));
                            let parts = parts.filter(|(_, (old, new))| old != new);
                            parts.map(|(name, _)| *name).collect::<Vec<_>>().join(", ")
                        };
                        return Err(format!("{}: {what}", krate()));
                    }
                    if !exports
                        .iter()
                        .all(|&name| find(map.exports, name).is_some())
                    {
                        return Err(format!("{}: shared generic instances", krate()));
                    }
                    changes
                        .translate(up, &map)
                        .ok_or_else(|| format!("{}: item numbers", krate()))?;
                    *content = current;
                }
            }
            (Used::Whole(id), None) => {
                if *id != identity(ctx, &known.path, &now) {
                    return Err(krate());
                }
            }
            _ => return Err(format!("{}: item map came or went", krate())),
        }
        let hash = svh(&known.path).ok_or_else(|| format!("{}: unreadable", krate()))?;
        if hash != known.svh {
            changes.hashes.push((known.svh, hash));
            known.svh = hash;
        }
        known.stamp = now;
    }
    Ok(changes)
}

/// A symbol's hash, and that of the same instance whichever crate has it.
pub(super) type Symbol = (u64, u64);

pub(super) fn symbol(name: &[u8]) -> Symbol {
    let instance = std::str::from_utf8(name).map_or(name, |name| size::instance(name).as_bytes());
    (self::name(name), self::name(instance))
}

/// The symbols this object defines, or looks for elsewhere.
pub(super) fn symbols<T>(
    object: &[u8],
    defined: bool,
    of: fn(&[u8]) -> T,
    out: &mut Vec<T>,
) -> Option<()> {
    use object::{Object, ObjectSymbol};
    let file = object::File::parse(object).ok()?;
    for symbol in file.symbols().filter(|s| s.is_undefined() != defined) {
        let name = symbol.name_bytes().ok()?;
        out.push(of(match file.format() {
            object::BinaryFormat::MachO => name.strip_prefix(b"_").unwrap_or(name),
            _ => name,
        }));
    }
    Some(())
}

/// Whether all the new objects take from elsewhere, and the old ones did not,
/// is an instance the old ones have (`defined`). Then both can be right and
/// still differ.
pub(super) fn takes_instances(
    old: &[Use],
    new: &[Use],
    defined: &[Symbol],
    undefined: &[Symbol],
) -> bool {
    fn exports(of: &[Use]) -> BTreeSet<u64> {
        let of = of.iter().flat_map(|of| match &of.of {
            Used::Items { exports, .. } => &exports[..],
            Used::Whole(_) => &[],
        });
        of.copied().collect()
    }
    let old = exports(old);
    let new = exports(new);
    let defined: BTreeSet<u64> = defined.iter().map(|symbol| symbol.1).collect();
    let mut taken = undefined
        .iter()
        .filter(|symbol| new.contains(&symbol.0) && !old.contains(&symbol.0))
        .peekable();
    taken.peek().is_some() && taken.all(|symbol| defined.contains(&symbol.1))
}

#[test]
fn only_instances_taken_from_elsewhere_excuse_a_difference() {
    let uses = |exports: &[u64]| {
        [Use {
            path: PathBuf::new(),
            stamp: String::new(),
            svh: 0,
            of: Used::Items {
                content: String::new(),
                groups: Vec::new(),
                exports: exports.to_vec(),
            },
        }]
    };
    let (own, theirs, function) = ((10, 1), (11, 1), (12, 12));
    let excused = |new: &[u64], defined: &[Symbol]| {
        takes_instances(
            &uses(&[9]),
            &uses(new),
            defined,
            &[(9, 9), theirs, function],
        )
    };
    assert!(excused(&[9, 11], &[own]));
    assert!(!excused(&[9], &[own]));
    assert!(!excused(&[9, 12], &[own]));
    assert!(!excused(&[9, 11, 12], &[own]));
    assert!(!excused(&[9, 11], &[]));
}

#[test]
fn instances_are_the_same_in_every_crate() {
    let of = |name: &str| size::instance(name).to_owned();
    let generic = "_RINvCsjccnkZYuDsx_4core9black_boxlE";
    assert_eq!(of(&format!("{generic}Cs4iI22uwyv2z_6middle")), generic);
    assert_eq!(of(&format!("{generic}Cs_4leaf")), generic);
    assert_eq!(of(&format!("{generic}Cs2_2_0x")), generic);
    let own = "_RINvCs1_4leaf3boxNtB2_1TE";
    assert_eq!(of(&format!("{own}B2_")), own);
    // This only looks like one: it is how the function is called.
    let b1 = "_RNvCs1_4leaf3B1_";
    for name in [generic, own, b1, "_RNvCs1_4leaf3get", "main", "Cs1_4leaf"] {
        assert_eq!(of(name), name);
    }
}
