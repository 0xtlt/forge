use crate::{scalar, Data, Map, Parser, Result, Segment, Select, Value, LIMIT};
use std::borrow::Cow;

pub(super) const UNTERMINATED_QUOTE: &str = "unterminated quoted scalar";

impl<'a> Parser<'a> {
    fn explicit_key(&self, pos: &mut usize) -> bool {
        if self.byte(*pos) == Some(b'?')
            && self.byte(*pos + 1).is_some_and(|b| b.is_ascii_whitespace())
        {
            *pos += 1;
            self.ws(pos);
            return true;
        }
        false
    }

    pub(super) fn ws(&self, pos: &mut usize) {
        loop {
            while self.byte(*pos).is_some_and(|c| c.is_ascii_whitespace()) {
                *pos += 1;
            }
            if self.byte(*pos) != Some(b'#')
                || (*pos != 0 && !self.text.as_bytes()[*pos - 1].is_ascii_whitespace())
            {
                break;
            }
            while !matches!(self.byte(*pos), None | Some(b'\r' | b'\n')) {
                *pos += 1;
            }
        }
    }

    fn line_break(&self, pos: &mut usize) -> bool {
        match self.byte(*pos) {
            Some(b'\r') => {
                *pos += 1;
                if self.byte(*pos) == Some(b'\n') {
                    *pos += 1;
                }
                true
            }
            Some(b'\n') => {
                *pos += 1;
                true
            }
            _ => false,
        }
    }

    fn fold(&self, pos: &mut usize, out: &mut String, escaped: bool) {
        self.line_break(pos);
        *pos = self.spaces(*pos);
        let mut blank = 0;
        while self.line_break(pos) {
            blank += 1;
            *pos = self.spaces(*pos);
        }
        if blank == 0 && !escaped {
            out.push(' ');
        }
        for _ in 0..blank {
            out.push('\n');
        }
    }

    pub(super) fn quoted(&self, pos: &mut usize) -> Result<Cow<'a, str>> {
        let q = self.text.as_bytes()[*pos];
        *pos += 1;
        let mut start = *pos;
        let mut out = None::<String>;
        while let Some(c) = self.byte(*pos) {
            if c == q {
                let piece = &self.text[start..*pos];
                *pos += 1;
                if q == b'\'' && self.byte(*pos) == Some(q) {
                    let buf = out.get_or_insert_with(String::new);
                    buf.push_str(piece);
                    buf.push('\'');
                    *pos += 1;
                    start = *pos;
                } else if let Some(mut buf) = out {
                    buf.push_str(piece);
                    return Ok(Cow::Owned(buf));
                } else {
                    return Ok(Cow::Borrowed(piece));
                }
            } else if c == b'\\' && q == b'"' {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(&self.text[start..*pos]);
                *pos += 1;
                if matches!(self.byte(*pos), Some(b'\r' | b'\n')) {
                    self.fold(pos, buf, true)
                } else {
                    buf.push(self.escape(pos)?);
                }
                start = *pos;
            } else if matches!(c, b'\r' | b'\n') {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(self.text[start..*pos].trim_end_matches([' ', '\t']));
                self.fold(pos, buf, false);
                start = *pos;
            } else {
                *pos += 1;
            }
        }
        Err(self.error(*pos, UNTERMINATED_QUOTE))
    }

    fn escape(&self, pos: &mut usize) -> Result<char> {
        let c = self
            .byte(*pos)
            .ok_or_else(|| self.error(*pos, "incomplete escape"))?;
        *pos += 1;
        Ok(match c {
            b'0' => '\0',
            b'a' => '\x07',
            b'b' => '\x08',
            b't' | b'\t' => '\t',
            b'n' => '\n',
            b'v' => '\x0b',
            b'f' => '\x0c',
            b'r' => '\r',
            b'e' => '\x1b',
            b'N' => '\u{85}',
            b'_' => '\u{a0}',
            b'L' => '\u{2028}',
            b'P' => '\u{2029}',
            b' ' | b'"' | b'/' | b'\\' => c as char,
            b'x' | b'u' | b'U' => {
                let n = if c == b'x' {
                    2
                } else if c == b'u' {
                    4
                } else {
                    8
                };
                let mut code = 0;
                for _ in 0..n {
                    let digit = self
                        .byte(*pos)
                        .and_then(|b| (b as char).to_digit(16))
                        .ok_or_else(|| self.error(*pos, "expected hex digit"))?;
                    code = (code << 4) | digit;
                    *pos += 1;
                }
                char::from_u32(code)
                    .ok_or_else(|| self.error(*pos - n, "invalid Unicode scalar"))?
            }
            _ => return Err(self.error(*pos - 1, "invalid double-quoted escape")),
        })
    }

    fn flow_plain(&self, pos: &mut usize) -> Result<Cow<'a, str>> {
        let mut start = *pos;
        let mut out = None::<String>;
        while let Some(c) = self.byte(*pos) {
            if b"[]{},".contains(&c)
                || c == b'#'
                    && (*pos == start || self.text.as_bytes()[*pos - 1].is_ascii_whitespace())
                || c == b':'
                    && self
                        .byte(*pos + 1)
                        .is_none_or(|b| b.is_ascii_whitespace() || b"[]{},".contains(&b))
            {
                break;
            }
            if c == b'\n' || c == b'\r' {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(self.text[start..*pos].trim_end_matches([' ', '\t']));
                self.fold(pos, buf, false);
                start = *pos;
                continue;
            }
            *pos += 1;
        }
        let tail = self.text[start..*pos].trim_end_matches([' ', '\t']);
        if let Some(mut buf) = out {
            buf.push_str(tail);
            buf.truncate(buf.trim_end_matches([' ', '\t', '\n']).len());
            return Ok(Cow::Owned(buf));
        }
        if tail.is_empty() {
            return Err(self.error(start, "expected flow scalar"));
        }
        Ok(Cow::Borrowed(tail))
    }

    pub(super) fn flow<S: Select>(
        &mut self,
        pos: &mut usize,
        depth: usize,
        select: S,
    ) -> Result<Value<'a>> {
        if depth > LIMIT {
            return Err(self.error(*pos, "nesting limit exceeded"));
        }
        self.ws(pos);
        let anchor = if self.byte(*pos) == Some(b'&') {
            let name = self.reserve_anchor(pos)?;
            self.ws(pos);
            Some(name)
        } else {
            None
        };
        let tag = if self.byte(*pos) == Some(b'!') {
            let tag = self.tag(pos, true)?;
            self.ws(pos);
            Some(tag)
        } else {
            None
        };
        let start = *pos;
        let branch = if anchor.is_some() { S::ALL } else { select };
        let data = match self.byte(*pos) {
            Some(b',' | b']' | b'}') if tag.is_some() => Data::Null,
            Some(b'[') => {
                *pos += 1;
                self.ws(pos);
                let mut items = Vec::new();
                let mut index = 0;
                while self.byte(*pos) != Some(b']') {
                    let key_start = *pos;
                    let explicit = self.explicit_key(pos);
                    let child = branch.child(Segment::Index(index));
                    let mut item = self.flow(pos, depth + 1, child)?;
                    self.ws(pos);
                    if self.byte(*pos) == Some(b':') {
                        if !explicit && self.text[key_start..*pos].contains(['\r', '\n']) {
                            return Err(self.error(key_start, "implicit keys must fit on one line"));
                        }
                        // A flow pair inside a sequence is a one-entry map.
                        let key = match item.data {
                            Data::String(s) => s,
                            _ => Cow::Borrowed(self.text[key_start..*pos].trim_end()),
                        };
                        *pos += 1;
                        self.ws(pos);
                        let value = if matches!(self.byte(*pos), Some(b',' | b']')) {
                            Value::new(*pos, Data::Null)
                        } else {
                            self.flow(pos, depth + 2, child.child(Segment::Key(&key)))?
                        };
                        if child.keep() {
                            item = Value::new(key_start, Data::Map(vec![(key, value)]));
                        } else {
                            item = Value::Null;
                        }
                        self.ws(pos);
                    }
                    if child.keep() {
                        items.push(item);
                    }
                    index += 1;
                    match self.byte(*pos) {
                        Some(b',') => {
                            *pos += 1;
                            self.ws(pos);
                        }
                        Some(b']') => break,
                        _ => return Err(self.error(*pos, "expected ',' or ']'")),
                    }
                }
                *pos += 1;
                Data::Seq(items)
            }
            Some(b'{') => {
                *pos += 1;
                self.ws(pos);
                let mut entries = Map::default();
                while self.byte(*pos) != Some(b'}') {
                    self.explicit_key(pos);
                    let key_start = *pos;
                    let anchor = if self.byte(*pos) == Some(b'&') {
                        let name = self.reserve_anchor(pos)?;
                        self.ws(pos);
                        Some(name)
                    } else {
                        None
                    };
                    if self.byte(*pos) == Some(b'!') {
                        self.tag(pos, true)?;
                        self.ws(pos);
                    }
                    let key = match self.byte(*pos) {
                        Some(b'"' | b'\'') => self.quoted(pos)?,
                        Some(b'*') => {
                            if *pos != key_start {
                                return Err(
                                    self.error(key_start, "aliases cannot have node properties")
                                );
                            }
                            self.alias_key(pos, depth + 1)?
                        }
                        Some(b':') => Cow::Borrowed(""),
                        Some(b'[' | b'{') => {
                            return Err(self.error(*pos, "expected a scalar mapping key"))
                        }
                        _ => self.flow_plain(pos)?,
                    };
                    if let Some(name) = anchor {
                        self.remember(name, &Value::new(key_start, Data::String(key.clone())))?;
                    }
                    self.ws(pos);
                    let value = if self.byte(*pos) == Some(b':') {
                        *pos += 1;
                        self.ws(pos);
                        if matches!(self.byte(*pos), Some(b',' | b'}')) {
                            Value::new(*pos, Data::Null)
                        } else {
                            self.flow(pos, depth + 1, branch.child(Segment::Key(&key)))?
                        }
                    } else {
                        Value::new(*pos, Data::Null)
                    };
                    entries.push(key, value, self.text, key_start, branch)?;
                    self.ws(pos);
                    match self.byte(*pos) {
                        Some(b',') => {
                            *pos += 1;
                            self.ws(pos);
                        }
                        Some(b'}') => break,
                        _ => return Err(self.error(*pos, "expected ',' or '}'")),
                    }
                }
                *pos += 1;
                Data::Map(entries.fields)
            }
            Some(b'*') if anchor.is_none() && tag.is_none() => {
                let mut value = self.alias(pos, depth)?;
                select.narrow(&mut value);
                return Ok(value);
            }
            Some(b'"' | b'\'') => Data::String(self.quoted(pos)?),
            Some(b'@' | b'`' | b'%' | b'|' | b'>' | b'*' | b'&') => {
                return Err(self.error(start, "unexpected flow indicator"))
            }
            Some(b'-' | b'?')
                if self
                    .byte(*pos + 1)
                    .is_none_or(|b| b.is_ascii_whitespace() || b",[]{}".contains(&b)) =>
            {
                return Err(self.error(start, "unexpected flow indicator"))
            }
            Some(_) if matches!(tag, Some("str" | "!")) => Data::String(self.flow_plain(pos)?),
            Some(_) => scalar::resolve(self.flow_plain(pos)?),
            None => return Err(self.error(start, "missing flow value")),
        };
        let mut value = Value::new(start, data);
        if let Some(tag) = tag {
            self.apply_tag(tag, &mut value)?;
        }
        if let Some(name) = anchor {
            self.remember(name, &value)?;
            select.narrow(&mut value);
        }
        Ok(value)
    }
}
