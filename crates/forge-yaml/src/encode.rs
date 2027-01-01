use crate::{scalar, Error, Result, Serialize, LIMIT};
use forge_serde::Serializer;
use std::fmt::{Arguments, Write};

pub fn to_string<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let mut out = Writer::default();
    value.serialize(&mut out)?;
    if out.depth != 0 || out.buf.is_empty() {
        return Err(out.error("incomplete YAML document"));
    }
    out.buf.push('\n');
    Ok(out.buf)
}

pub fn to_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    to_string(value).map(String::into_bytes)
}

#[derive(Default)]
struct Writer {
    buf: String,
    depth: usize,
    empty: bool,
}

impl Writer {
    fn begin(&mut self) -> Result<()> {
        if self.depth >= LIMIT {
            return Err(self.error("nesting limit exceeded"));
        }
        self.depth += 1;
        self.empty = true;
        Ok(())
    }
    fn end(&mut self, empty: &str) -> Result<()> {
        self.depth = self
            .depth
            .checked_sub(1)
            .ok_or_else(|| self.error("unmatched delimiter"))?;
        if self.empty {
            self.space();
            self.buf.push_str(empty);
        }
        self.empty = false;
        Ok(())
    }
    fn space(&mut self) {
        if self.depth > 0 {
            self.buf.push(' ');
        }
    }
    fn indent(&mut self) {
        if !self.buf.is_empty() {
            self.buf.push('\n');
        }
        for _ in 1..self.depth {
            self.buf.push_str("  ");
        }
        self.empty = false;
    }
    fn quoted(&mut self, s: &str) {
        self.buf.push('"');
        let mut start = 0;
        for (i, c) in s.char_indices() {
            if !matches!(
                c,
                '"' | '\\' | '\u{2028}' | '\u{2029}' | '\u{feff}' | '\u{fffe}' | '\u{ffff}'
            ) && !c.is_control()
            {
                continue;
            }
            self.buf.push_str(&s[start..i]);
            match c {
                '"' => self.buf.push_str("\\\""),
                '\\' => self.buf.push_str("\\\\"),
                '\n' => self.buf.push_str("\\n"),
                '\r' => self.buf.push_str("\\r"),
                '\t' => self.buf.push_str("\\t"),
                _ => write!(self.buf, "\\u{:04X}", c as u32).unwrap(),
            }
            start = i + c.len_utf8();
        }
        self.buf.push_str(&s[start..]);
        self.buf.push('"');
    }
}

impl Serializer for Writer {
    fn error(&self, msg: &'static str) -> Error {
        Error::at(self.buf.as_bytes(), self.buf.len(), msg)
    }
    fn null(&mut self) -> Result<()> {
        self.space();
        self.buf.push_str("null");
        Ok(())
    }
    fn boolean(&mut self, b: bool) -> Result<()> {
        self.space();
        self.buf.push_str(if b { "true" } else { "false" });
        Ok(())
    }
    fn signed(&mut self, v: i128) -> Result<()> {
        self.space();
        write!(self.buf, "{v}").unwrap();
        Ok(())
    }
    fn unsigned(&mut self, v: u128) -> Result<()> {
        self.space();
        write!(self.buf, "{v}").unwrap();
        Ok(())
    }
    fn float(&mut self, v: f64, repr: Arguments<'_>) -> Result<()> {
        self.space();
        if v.is_nan() {
            self.buf.push_str(".nan")
        } else if v.is_infinite() {
            self.buf.push_str(if v.is_sign_negative() {
                "-.inf"
            } else {
                ".inf"
            })
        } else {
            self.buf.write_fmt(repr).unwrap()
        }
        Ok(())
    }
    fn string(&mut self, value: &str) -> Result<()> {
        self.space();
        self.quoted(value);
        Ok(())
    }
    fn begin_map(&mut self) -> Result<()> {
        self.begin()
    }
    fn key(&mut self, key: &str, _: bool) -> Result<()> {
        self.indent();
        if scalar::plain_key(key) {
            self.buf.push_str(key)
        } else {
            self.quoted(key)
        }
        self.buf.push(':');
        Ok(())
    }
    fn end_map(&mut self) -> Result<()> {
        self.end("{}")
    }
    fn begin_seq(&mut self) -> Result<()> {
        self.begin()
    }
    fn element(&mut self, _: bool) -> Result<()> {
        self.indent();
        self.buf.push('-');
        Ok(())
    }
    fn end_seq(&mut self) -> Result<()> {
        self.end("[]")
    }
}
