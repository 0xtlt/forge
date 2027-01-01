//! Directives and safe node properties. Application tags are inert annotations.
//! Never construct user-defined objects or dereference a tag URI.
use crate::{scalar, Data, Parser, Result, Value};

const CORE: &str = "tag:yaml.org,2002:";

impl<'a> Parser<'a> {
    pub(super) fn directive(
        &mut self,
        pos: usize,
        line: &'a str,
        version: &mut bool,
    ) -> Result<()> {
        let mut words = line.split_ascii_whitespace();
        match words.next() {
            Some("%YAML") => {
                let Some(v) = words.next() else {
                    return Err(self.error(pos, "missing YAML version"));
                };
                let valid = v
                    .strip_prefix("1.")
                    .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()));
                if *version || !valid || words.next().is_some() {
                    return Err(self.error(pos, "invalid or duplicate YAML version"));
                }
                *version = true;
            }
            Some("%TAG") => {
                let (Some(handle), Some(prefix)) = (words.next(), words.next()) else {
                    return Err(self.error(pos, "incomplete tag directive"));
                };
                if !handle.starts_with('!')
                    || !handle.ends_with('!')
                    || words.next().is_some()
                    || self.handles.insert(handle, prefix).is_some()
                {
                    return Err(self.error(pos, "invalid or duplicate tag handle"));
                }
            }
            Some("%") | None => return Err(self.error(pos, "missing directive name")),
            // Reserved directives have no effect on the core data model.
            _ => {}
        }
        Ok(())
    }

    /// Return the suffix of a standard tag, or an empty string for an
    /// application annotation. Resolve handles only within this document.
    pub(super) fn tag(&self, pos: &mut usize, flow: bool) -> Result<&'a str> {
        let start = *pos;
        *pos += 1;
        if self.byte(*pos) == Some(b'<') {
            *pos += 1;
            let name = *pos;
            while self
                .byte(*pos)
                .is_some_and(|b| b != b'>' && !b.is_ascii_whitespace())
            {
                *pos += 1;
            }
            if *pos == name || self.byte(*pos) != Some(b'>') {
                return Err(self.error(start, "invalid verbatim tag"));
            }
            let full = &self.text[name..*pos];
            *pos += 1;
            return Ok(full.strip_prefix(CORE).unwrap_or(""));
        }
        while self
            .byte(*pos)
            .is_some_and(|b| !b.is_ascii_whitespace() && !b",[]{}".contains(&b))
        {
            *pos += 1;
        }
        if !flow && self.byte(*pos).is_some_and(|b| !b.is_ascii_whitespace()) {
            return Err(self.error(start, "invalid tag suffix"));
        }
        let raw = &self.text[start..*pos];
        if raw == "!" {
            return Ok("!");
        }
        let n = raw[1..].find('!').map_or(1, |i| i + 2);
        let (handle, suffix) = raw.split_at(n);
        if suffix.is_empty() {
            return Err(self.error(start, "missing tag suffix"));
        }
        let prefix = match self.handles.get(handle) {
            Some(prefix) => *prefix,
            None if handle == "!!" => CORE,
            None if handle == "!" => "",
            None => return Err(self.error(start, "unknown tag handle")),
        };
        Ok(if prefix == CORE { suffix } else { "" })
    }

    pub(super) fn apply_tag(&self, tag: &str, value: &mut Value<'a>) -> Result<()> {
        if matches!(tag, "int" | "float" | "bool" | "null") {
            if let Data::String(text) = &value.data {
                value.data = scalar::resolve(text.clone());
            }
        }
        match (tag, &value.data) {
            ("str" | "!", Data::String(_))
            | ("seq" | "omap", Data::Seq(_))
            | ("map" | "set", Data::Map(_))
            | ("float", Data::Number(_))
            | ("null", Data::Null)
            | ("bool", Data::Bool(_)) => {}
            ("int", Data::Number(n))
                if n.trim_start_matches(['+', '-'])
                    .bytes()
                    .all(|b| b.is_ascii_digit()) => {}
            ("str" | "!", Data::Null) => value.data = Data::String("".into()),
            ("str" | "int" | "float" | "bool" | "null" | "seq" | "map", _) => {
                return Err(self.error(value.offset, "incompatible YAML tag"))
            }
            _ => {}
        }
        Ok(())
    }
}
