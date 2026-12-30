//! YAML 1.2 core documents and streams with string mapping keys. Alias expansion
//! and nesting are limited per document. The writer emits block collections
//! and quotes strings so implicit scalar resolution cannot change their type.
#![forbid(unsafe_code)]
mod block;
mod encode;
mod flow;
mod scalar;
mod stream;
mod tag;

pub use encode::{to_string, to_vec};
use forge_serde::{select::Select, Fields, Tree};
pub use forge_serde::{CompactStr, Data, Deserialize, Error, Result, Segment, Serialize, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
pub use stream::{stream, YamlStream};

const LIMIT: usize = 64;
const ALIAS_BYTES: usize = 8 << 20;
const MAX_ANCHORS: usize = 4096;

/// Extract one literal key or sequence index, validating the entire document.
/// A missing key, out-of-bounds index or incompatible container returns None.
pub fn get<'de, 'k>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    key: impl Into<Segment<'k>>,
) -> Result<Option<Value<'de>>> {
    get_path(input, &[key.into()])
}

/// Select a nested value by literal keys and zero-based indices. An empty
/// path selects the root. Unrelated collections are checked and discarded.
/// Anchors are retained for later aliases, subject to the usual limits.
///
/// ```
/// let path = &["user".into(), "ports".into(), 1.into()];
/// let port = forge_yaml::get_path("user: {ports: [80, 443]}", path)?;
/// assert_eq!(port.unwrap().as_u64(), Some(443));
/// # Ok::<_, forge_yaml::Error>(())
/// ```
pub fn get_path<'de>(
    input: &'de (impl AsRef<[u8]> + ?Sized),
    path: &[Segment<'_>],
) -> Result<Option<Value<'de>>> {
    let text = utf8(input.as_ref())?;
    let value = Parser::new(text)?.document(Some(path))?;
    Ok(forge_serde::select::selected(value, path))
}

pub fn from_str<'de, T: Deserialize<'de>>(input: &'de str) -> Result<T> {
    let value = Parser::new(input)?.document(())?;
    Tree::new(input.as_bytes(), value).decode()
}

pub fn from_slice<'de, T: Deserialize<'de>>(input: &'de [u8]) -> Result<T> {
    from_str(utf8(input)?)
}

fn utf8(input: &[u8]) -> Result<&str> {
    std::str::from_utf8(input).map_err(|e| Error::at(input, e.valid_up_to(), "invalid UTF-8"))
}

#[derive(Copy, Clone)]
struct Line {
    start: usize,
    end: usize,
    indent: usize,
    newline: bool,
}

struct Parser<'a> {
    text: &'a str,
    lines: Vec<Line>,
    line: usize,
    handles: HashMap<&'a str, &'a str>,
    anchors: HashMap<&'a str, Option<Anchor<'a>>>,
    budget: usize,
}

struct Anchor<'a> {
    value: Value<'a>,
    bytes: usize,
    height: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Result<Self> {
        let mut lines = Vec::new();
        let mut start = if text.starts_with('\u{feff}') { 3 } else { 0 };
        let bytes = text.as_bytes();
        while start < bytes.len() {
            let mut end = start;
            while end < bytes.len() && !matches!(bytes[end], b'\n' | b'\r') {
                if matches!(bytes[end],0..=8|11|12|14..=31|127) {
                    return Err(Error::at(bytes, end, "control character in input"));
                }
                end += 1;
            }
            let indent = bytes[start..end].iter().take_while(|c| **c == b' ').count();
            lines.push(Line {
                start,
                end,
                indent,
                newline: end < bytes.len(),
            });
            if bytes.get(end) == Some(&b'\r') && bytes.get(end + 1) == Some(&b'\n') {
                end += 1
            }
            start = end + 1;
        }
        Ok(Self {
            text,
            lines,
            line: 0,
            handles: HashMap::new(),
            anchors: HashMap::new(),
            budget: ALIAS_BYTES,
        })
    }

    #[cold]
    fn error(&self, pos: usize, msg: &'static str) -> Error {
        Error::at(self.text.as_bytes(), pos, msg)
    }
    fn byte(&self, pos: usize) -> Option<u8> {
        self.text.as_bytes().get(pos).copied()
    }
    fn spaces(&self, mut pos: usize) -> usize {
        while matches!(self.byte(pos), Some(b' ' | b'\t')) {
            pos += 1;
        }
        pos
    }

    fn name(&self, pos: &mut usize) -> Result<&'a str> {
        let start = *pos;
        while self
            .byte(*pos)
            .is_some_and(|c| !c.is_ascii_whitespace() && !b",[]{}".contains(&c))
        {
            *pos += 1
        }
        if *pos == start {
            return Err(self.error(start, "expected anchor name"));
        }
        Ok(&self.text[start..*pos])
    }

    fn reserve_anchor(&mut self, pos: &mut usize) -> Result<&'a str> {
        *pos += 1;
        let name = self.name(pos)?;
        if self.anchors.len() >= MAX_ANCHORS {
            return Err(self.error(*pos, "too many anchors"));
        }
        // A pending anchor cannot alias itself, even if it shadows a name.
        self.anchors.insert(name, None);
        Ok(name)
    }

    fn remember(&mut self, name: &'a str, value: &Value<'a>) -> Result<()> {
        let (bytes, height) = weight(value);
        self.budget = self
            .budget
            .checked_sub(bytes)
            .ok_or_else(|| self.error(value.offset, "anchor memory limit exceeded"))?;
        self.anchors.insert(
            name,
            Some(Anchor {
                value: value.clone(),
                bytes,
                height,
            }),
        );
        Ok(())
    }

    fn alias(&mut self, pos: &mut usize, depth: usize) -> Result<Value<'a>> {
        let start = *pos;
        *pos += 1;
        let name = self.name(pos)?;
        self.resolve_alias(start, name, depth)
    }

    fn alias_key(&mut self, pos: &mut usize, depth: usize) -> Result<Cow<'a, str>> {
        let start = *pos;
        *pos += 1;
        let mut name = self.name(pos)?;
        // In *k: : value, the separate colon ends the key.
        if let Some(prefix) = name.strip_suffix(':') {
            let mut next = *pos;
            self.ws(&mut next);
            if self.byte(next) != Some(b':') {
                *pos -= 1;
                name = prefix;
            }
        }
        match self.resolve_alias(start, name, depth)?.data {
            Data::String(key) => Ok(key),
            _ => Err(self.error(start, "expected string key")),
        }
    }

    fn resolve_alias(&mut self, start: usize, name: &str, depth: usize) -> Result<Value<'a>> {
        let anchor = self
            .anchors
            .get(name)
            .and_then(Option::as_ref)
            .ok_or_else(|| self.error(start, "unknown or recursive alias"))?;
        if depth + anchor.height > LIMIT {
            return Err(self.error(start, "alias nesting limit exceeded"));
        }
        self.budget = self
            .budget
            .checked_sub(anchor.bytes)
            .ok_or_else(|| self.error(start, "alias expansion limit exceeded"))?;
        let mut copy = anchor.value.clone();
        copy.offset = start;
        Ok(copy)
    }
}

// Charge borrowed bytes as well as storage. A borrowed scalar can become an
// owned String during typed decoding. Charge before cloning any subtree.
fn weight(value: &Value<'_>) -> (usize, usize) {
    let mut bytes = std::mem::size_of::<Value<'_>>();
    let mut height = 0;
    let mut add = |child: &Value<'_>, extra: usize| {
        let (n, h) = weight(child);
        bytes = bytes.saturating_add(n).saturating_add(extra);
        height = height.max(h + 1);
    };
    match &value.data {
        Data::Map(entries) => {
            for (k, v) in entries {
                add(v, k.len() + std::mem::size_of::<Cow<'_, str>>());
            }
        }
        Data::Seq(xs) => {
            for x in xs {
                add(x, 0)
            }
        }
        Data::String(s) | Data::Number(s) => bytes = bytes.saturating_add(s.len()),
        _ => {}
    }
    (bytes, height)
}

#[derive(Default)]
struct Map<'a> {
    fields: Fields<'a>,
    keys: Option<HashSet<Cow<'a, str>>>,
}
impl<'a> Map<'a> {
    fn push(
        &mut self,
        key: Cow<'a, str>,
        value: Value<'a>,
        src: &str,
        pos: usize,
        select: impl Select,
    ) -> Result<()> {
        // A projected map still needs every key to detect duplicates.
        if !select.complete() {
            let keys = self.keys.get_or_insert_with(HashSet::new);
            if !keys.insert(key.clone()) {
                return Err(Error::at(src.as_bytes(), pos, "duplicate mapping key"));
            }
            if select.child(Segment::Key(&key)).keep() {
                self.fields.push((key, value));
            }
            return Ok(());
        }
        if self.fields.len() == 32 {
            self.keys = Some(self.fields.iter().map(|(k, _)| k.clone()).collect());
        }
        let duplicate = if let Some(keys) = &mut self.keys {
            !keys.insert(key.clone())
        } else {
            self.fields.iter().any(|(k, _)| *k == key)
        };
        if duplicate {
            return Err(Error::at(src.as_bytes(), pos, "duplicate mapping key"));
        }
        self.fields.push((key, value));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_keeps_one_branch_and_the_original_anchor() {
        let mut parser = Parser::new("x: &x [a, b, c]\ny: *x\nz: [d, e]").unwrap();
        let path = [Segment::Key("y"), Segment::Index(2)];
        let projected = parser.document(Some(path.as_slice())).unwrap();
        assert_eq!(projected.as_object().unwrap().len(), 1);
        assert_eq!(projected["y"].as_array().unwrap().len(), 1);
        assert_eq!(projected["y"][0].as_str(), Some("c"));
        let anchor = parser.anchors["x"].as_ref().unwrap();
        assert_eq!(anchor.value.as_array().unwrap().len(), 3);
    }
}
