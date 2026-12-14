//! LLD's reproducer contains the buffers it opened (including temporary
//! objects), not a directory listing or a reconstruction from `--extern`.
//! Never extract it. Accept only regular ustar files and PAX long paths.

use super::{check, invalid};
use forge::receipt::{literal, loaded_offset, members};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, Read};

fn text(bytes: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| invalid("non-UTF8 linker input"))
}

fn field(bytes: &[u8]) -> io::Result<&str> {
    text(bytes.split(|b| *b == 0).next().unwrap_or_default())
}

fn octal(bytes: &[u8]) -> io::Result<usize> {
    usize::from_str_radix(field(bytes)?.trim(), 8).map_err(|_| invalid("invalid tar header"))
}

pub(super) fn reproduce(mut reader: impl Read, mut accept: impl FnMut(&str, &[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut long = None;
    let mut header = [0; 512];
    loop {
        reader.read_exact(&mut header)?;
        if header == [0; 512] {
            reader.read_exact(&mut header)?;
            check(header == [0; 512] && long.is_none() && reader.read(&mut header)? == 0, "bad reproducer trailer")?;
            break;
        }
        let sum = octal(&header[148..156])?;
        header[148..156].fill(b' ');
        check(&header[257..262] == b"ustar" && header.iter().map(|b| usize::from(*b)).sum::<usize>() == sum, "bad reproducer header")?;
        let size = octal(&header[124..136])?;
        let mut bytes = Vec::new();
        reader.by_ref().take(size as u64).read_to_end(&mut bytes)?;
        check(bytes.len() == size, "short linker input")?;
        let mut padding = [0; 512];
        reader.read_exact(&mut padding[..(512 - size % 512) % 512])?;
        if header[156] == b'x' {
            let (len, record) = text(&bytes)?.split_once(' ').ok_or_else(|| invalid("invalid PAX header"))?;
            check(long.is_none() && len.parse::<usize>() == Ok(size), "unsupported PAX records")?;
            long = Some(record.strip_prefix("path=").and_then(|s| s.strip_suffix('\n')).ok_or_else(|| invalid("unsupported PAX key"))?.to_owned());
            continue;
        }
        check(matches!(header[156], b'0' | 0), "unsupported tar entry")?;
        let prefix = field(&header[345..500])?;
        let name = field(&header[..100])?;
        let name = long.take().unwrap_or_else(|| if prefix.is_empty() { name.to_owned() } else { format!("{prefix}/{name}") });
        let relative = name.strip_prefix("repro/").ok_or_else(|| invalid("unexpected reproducer root"))?;
        check(!relative.split('/').any(|s| matches!(s, "" | "." | "..")), "ambiguous linker input")?;
        let path = format!("/{relative}");
        accept(&path, &bytes)?;
    }
    Ok(())
}

pub(super) struct Row {
    address: u64,
    end: u64,
    input: String,
}

// Resolve every file-backed map row, not just the one containing SQL.
pub(super) fn rows(map: &str, files: &BTreeMap<String, Value>) -> io::Result<Vec<Row>> {
    let mut rows = Vec::new();
    for line in map.lines().filter(|line| line.contains(":(")) {
        let mut cols = line.split_ascii_whitespace();
        let hex = |v: Option<&str>| u64::from_str_radix(v.unwrap_or_default(), 16).map_err(|_| invalid("invalid map address"));
        let address = hex(cols.next())?;
        let _lma = hex(cols.next())?;
        let size = hex(cols.next())?;
        let _align = cols.next();
        let input = cols.next().ok_or_else(|| invalid("missing map contribution"))?;
        let (source, _) = input.split_once(":(").ok_or_else(|| invalid("malformed map row"))?;
        check(input.ends_with(')') && cols.next().is_none(), "ambiguous map row")?;
        if source != "<internal>" {
            let (file, member) = match source.split_once('(') {
                Some((file, m)) => (file, Some(m.strip_suffix(')').ok_or_else(|| invalid("bad member"))?)),
                None => (source, None),
            };
            let mut path = std::path::PathBuf::new();
            for part in std::path::Path::new(file).components() {
                if part == std::path::Component::ParentDir { check(path.pop(), "bad map path")?; } else { path.push(part); }
            }
            let record = files.get(super::path_str(&path)?).ok_or_else(|| invalid("unknown map input"))?;
            check(record["origin"] != "lld-control" && match member {
                Some(name) => record["members"][name].is_string(),
                None => record["members"].is_null(),
            }, "unknown map member")?;
        }
        rows.push(Row { address, end: address.checked_add(size).ok_or_else(|| invalid("map overflow"))?, input:input.to_owned() });
    }
    Ok(rows)
}

// The archive index contains even unextracted members. Keep the separate
// set of object/member contributions LLD actually placed in the image.
pub(super) fn live_inputs(rows: &[Row]) -> std::collections::BTreeSet<&str> {
    rows.iter().filter(|r| r.address != 0 && r.address < r.end)
        .filter_map(|r| r.input.split_once(":(").map(|(source,_)| source)).collect()
}

pub(super) fn embedded(elf: &[u8], rows: &[Row], archive: &str, section: &str, bytes: &[u8]) -> io::Result<Value> {
    let data = std::fs::read(archive)?;
    let mut proof = None;
    for (member, object) in members(&data).ok_or_else(|| invalid("invalid archive"))? {
        if literal(&object, bytes) != Some(section) { continue }
        let key = format!("{archive}({member}):({section})");
        let mut live = rows.iter().filter(|r| r.input == key);
        let row = live.next().ok_or_else(|| invalid("missing live migration section"))?;
        check(proof.is_none() && live.next().is_none() && row.end - row.address == bytes.len() as u64
            && rows.iter().filter(|r| r.address < row.end && row.address < r.end && r.address < r.end).count() == 1,
            "ambiguous or overlapping contribution")?;
        let offset = loaded_offset(elf, row.address, bytes).ok_or_else(|| invalid("unmapped or changed migration"))?;
        proof = Some(json!({"member":member, "member_sha256":crate::sha256::hex_of(&object), "vma":row.address, "offset":offset, "length":bytes.len()}));
    }
    proof.ok_or_else(|| invalid("missing exact allocated archive section"))
}
