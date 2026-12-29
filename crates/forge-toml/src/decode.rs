use crate::{
    scalar,
    table::{Declaration, Table},
    Data, Error, Result, Segment, Value, LIMIT,
};
use forge_serde::select::Select;
use std::borrow::Cow;

pub fn document<'a>(text: &'a str, select: impl Select) -> Result<Value<'a>> {
    let mut p = Parser {
        text,
        pos: if text.starts_with('\u{feff}') { 3 } else { 0 },
    };
    let mut root = Table::new(0, 0, Declaration::Header);
    let mut current = &mut root;
    let mut branch = select;
    p.lines()?;
    while p.pos < text.len() {
        if p.eat(b'[') {
            let array = p.eat(b'[');
            let mut table = &mut root;
            branch = select;
            loop {
                p.spaces();
                let start = p.pos;
                let key = p.key()?;
                p.spaces();
                let more = p.eat(b'.');
                let kind = if more {
                    Declaration::Implicit
                } else if array {
                    Declaration::Array
                } else {
                    Declaration::Header
                };
                table = table.open(key, kind, text.as_bytes(), start, &mut branch)?;
                if !more {
                    break;
                }
            }
            if !p.eat(b']') || (array && !p.eat(b']')) {
                return Err(p.error("unclosed table header"));
            }
            current = table;
        } else {
            p.pair(current, branch)?;
        }
        p.spaces();
        p.comment()?;
        if p.pos < text.len() && !p.newline() {
            return Err(p.error("expected a line break"));
        }
        p.lines()?;
    }
    Ok(root.finish(select))
}

struct Parser<'a> {
    text: &'a str,
    pos: usize,
}
impl<'a> Parser<'a> {
    #[cold]
    fn error(&self, msg: &'static str) -> Error {
        Error::at(self.text.as_bytes(), self.pos, msg)
    }
    fn byte(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }
    fn rest(&self) -> &'a [u8] {
        &self.text.as_bytes()[self.pos..]
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.byte() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn newline(&mut self) -> bool {
        if self.eat(b'\n') {
            true
        } else if self.rest().starts_with(b"\r\n") {
            self.pos += 2;
            true
        } else {
            false
        }
    }
    fn spaces(&mut self) {
        while matches!(self.byte(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }
    fn comment(&mut self) -> Result<()> {
        if self.eat(b'#') {
            while let Some(c) = self.byte() {
                if c == b'\n' || c == b'\r' {
                    break;
                }
                if control(c) {
                    return Err(self.error("control character in comment"));
                }
                self.pos += 1;
            }
        }
        Ok(())
    }
    fn lines(&mut self) -> Result<()> {
        loop {
            self.spaces();
            self.comment()?;
            if !self.newline() {
                return Ok(());
            }
        }
    }

    fn key(&mut self) -> Result<Cow<'a, str>> {
        if let Some(q @ (b'\'' | b'"')) = self.byte() {
            return self.string(q, false);
        }
        let start = self.pos;
        while self
            .byte()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        {
            self.pos += 1
        }
        if start == self.pos {
            return Err(self.error("expected a bare or quoted key"));
        }
        Ok(Cow::Borrowed(&self.text[start..self.pos]))
    }

    fn pair(&mut self, mut table: &mut Table<'a>, mut select: impl Select) -> Result<()> {
        loop {
            self.spaces();
            let start = self.pos;
            let key = self.key()?;
            self.spaces();
            if self.eat(b'.') {
                table = table.open(
                    key,
                    Declaration::Dotted,
                    self.text.as_bytes(),
                    start,
                    &mut select,
                )?;
                continue;
            }
            if !self.eat(b'=') {
                return Err(self.error("expected '='"));
            }
            self.spaces();
            let child = select.child(Segment::Key(&key));
            let value = self.value(table.depth + 1, child)?;
            return table.insert(key, value, self.text.as_bytes(), start, child);
        }
    }

    fn value(&mut self, depth: usize, select: impl Select) -> Result<Value<'a>> {
        if depth > LIMIT {
            return Err(self.error("nesting limit exceeded"));
        }
        let pos = self.pos;
        let data = match self.byte() {
            Some(q @ (b'\'' | b'"')) => Data::String(self.string(q, true)?),
            Some(b'[') => {
                self.pos += 1;
                self.lines()?;
                let mut values = Vec::new();
                let mut index = 0;
                while !self.eat(b']') {
                    let child = select.child(Segment::Index(index));
                    let value = self.value(depth + 1, child)?;
                    if child.keep() {
                        values.push(value);
                    }
                    index += 1;
                    self.lines()?;
                    if self.eat(b']') {
                        break;
                    }
                    if !self.eat(b',') {
                        return Err(self.error("expected ',' or ']'"));
                    }
                    self.lines()?;
                }
                Data::Seq(values)
            }
            Some(b'{') => {
                self.pos += 1;
                self.spaces();
                let mut table = Table::new(pos, depth, Declaration::Dotted);
                if !self.eat(b'}') {
                    loop {
                        self.pair(&mut table, select)?;
                        self.spaces();
                        if self.eat(b'}') {
                            break;
                        }
                        if !self.eat(b',') {
                            return Err(self.error("expected ',' or '}'"));
                        }
                    }
                }
                return Ok(table.finish(select));
            }
            _ => {
                while let Some(c) = self.byte() {
                    if c == b' '
                        && self.pos - pos == 10
                        && scalar::date_prefix(&self.text.as_bytes()[pos..self.pos])
                        && self.rest().get(1).is_some_and(u8::is_ascii_digit)
                    {
                        self.pos += 1;
                        continue;
                    }
                    if matches!(c, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#') {
                        break;
                    }
                    self.pos += 1;
                }
                scalar::parse(&self.text[pos..self.pos])
                    .ok_or_else(|| Error::at(self.text.as_bytes(), pos, "invalid TOML value"))?
            }
        };
        Ok(Value::new(pos, data))
    }

    fn string(&mut self, q: u8, allow_multi: bool) -> Result<Cow<'a, str>> {
        self.pos += 1;
        let multi = allow_multi && self.rest().starts_with(&[q, q]);
        if multi {
            self.pos += 2;
            self.newline();
        }
        let mut start = self.pos;
        let mut out = None::<String>;
        while let Some(c) = self.byte() {
            if c == q {
                let mut end = self.pos;
                self.pos += 1;
                if multi {
                    if !self.rest().starts_with(&[q, q]) {
                        continue;
                    }
                    self.pos += 2;
                    // Up to two quotes immediately before the final delimiter
                    // are part of the text.
                    for _ in 0..2 {
                        if self.eat(q) {
                            end += 1
                        }
                    }
                }
                let tail = &self.text[start..end];
                return if let Some(mut buf) = out {
                    buf.push_str(tail);
                    Ok(Cow::Owned(buf))
                } else {
                    Ok(Cow::Borrowed(tail))
                };
            }
            if c == b'\\' && q == b'"' {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(&self.text[start..self.pos]);
                self.pos += 1;
                if multi && matches!(self.byte(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                    self.spaces();
                    if !self.newline() {
                        return Err(self.error("expected a line continuation"));
                    }
                    loop {
                        self.spaces();
                        if !self.newline() {
                            break;
                        }
                    }
                } else {
                    buf.push(self.escape()?);
                }
                start = self.pos;
            } else if c == b'\r' && multi && self.rest().starts_with(b"\r\n") {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(&self.text[start..self.pos]);
                buf.push('\n');
                self.pos += 2;
                start = self.pos;
            } else if control(c) && !(multi && c == b'\n') {
                return Err(self.error("control character in string"));
            } else {
                self.pos += 1;
            }
        }
        Err(self.error("unterminated string"))
    }

    fn escape(&mut self) -> Result<char> {
        let c = self.byte().ok_or_else(|| self.error("incomplete escape"))?;
        self.pos += 1;
        match c {
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b'b' => Ok('\x08'),
            b'f' => Ok('\x0c'),
            b't' => Ok('\t'),
            b'"' | b'\\' => Ok(c as char),
            b'u' | b'U' => {
                let n = if c == b'u' { 4 } else { 8 };
                let mut value = 0u32;
                for _ in 0..n {
                    let digit = self
                        .byte()
                        .and_then(|b| (b as char).to_digit(16))
                        .ok_or_else(|| self.error("expected hex digit"))?;
                    self.pos += 1;
                    value = (value << 4) | digit;
                }
                char::from_u32(value).ok_or_else(|| self.error("invalid Unicode scalar"))
            }
            _ => Err(self.error("invalid escape")),
        }
    }
}

fn control(c: u8) -> bool {
    (c < b' ' && c != b'\t') || c == 127
}
