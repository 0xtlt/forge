use crate::{Error, Result, Serialize, LIMIT};
use forge_serde::Serializer;
use std::fmt::{Arguments, Write};

pub fn to_string<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let mut out = Writer::default();
    value.serialize(&mut out)?;
    if !out.document || out.depth != 0 {
        return Err(out.error("expected a TOML table document"));
    }
    Ok(out.buf)
}

pub fn to_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>> {
    to_string(value).map(String::into_bytes)
}

#[derive(Default)]
struct Writer {
    buf: String,
    depth: usize,
    document: bool,
}

impl Writer {
    fn nested(&self) -> Result<()> {
        if self.depth == 0 {
            return Err(self.error("TOML root must be a table"));
        }
        if self.depth > LIMIT {
            return Err(self.error("nesting limit exceeded"));
        }
        Ok(())
    }
    fn quoted(&mut self, s: &str) {
        self.buf.push('"');
        let mut start = 0;
        for (i, c) in s.bytes().enumerate() {
            if !matches!(c, 0..=31 | 127 | b'\\' | b'"') {
                continue;
            }
            self.buf.push_str(&s[start..i]);
            match c {
                b'"' => self.buf.push_str("\\\""),
                b'\\' => self.buf.push_str("\\\\"),
                b'\n' => self.buf.push_str("\\n"),
                b'\r' => self.buf.push_str("\\r"),
                b'\t' => self.buf.push_str("\\t"),
                _ => write!(self.buf, "\\u{c:04X}").unwrap(),
            }
            start = i + 1;
        }
        self.buf.push_str(&s[start..]);
        self.buf.push('"');
    }

    fn integer(&mut self, n: impl TryInto<i64>) -> Result<()> {
        self.nested()?;
        let n = n
            .try_into()
            .map_err(|_| self.error("integer outside TOML signed 64-bit range"))?;
        write!(self.buf, "{n}").unwrap();
        Ok(())
    }
}

impl Serializer for Writer {
    const OMIT_NONE: bool = true;
    fn error(&self, msg: &'static str) -> Error {
        Error::at(self.buf.as_bytes(), self.buf.len(), msg)
    }
    fn null(&mut self) -> Result<()> {
        Err(self.error("TOML cannot represent null here"))
    }
    fn boolean(&mut self, b: bool) -> Result<()> {
        self.nested()?;
        self.buf.push_str(if b { "true" } else { "false" });
        Ok(())
    }
    fn signed(&mut self, v: i128) -> Result<()> {
        self.integer(v)
    }
    fn unsigned(&mut self, v: u128) -> Result<()> {
        self.integer(v)
    }
    fn float(&mut self, v: f64, repr: Arguments<'_>) -> Result<()> {
        self.nested()?;
        if v.is_nan() {
            self.buf.push_str("nan")
        } else if v.is_infinite() {
            self.buf
                .push_str(if v.is_sign_negative() { "-inf" } else { "inf" })
        } else {
            self.buf.write_fmt(repr).unwrap()
        }
        Ok(())
    }
    fn string(&mut self, value: &str) -> Result<()> {
        self.nested()?;
        self.quoted(value);
        Ok(())
    }
    fn begin_map(&mut self) -> Result<()> {
        if self.depth == 0 {
            if self.document {
                return Err(self.error("expected a single document"));
            }
            self.document = true;
        } else {
            self.nested()?;
            self.buf.push('{');
        }
        self.depth += 1;
        Ok(())
    }
    fn key(&mut self, key: &str, first: bool) -> Result<()> {
        self.nested()?;
        if self.depth == 1 {
            if !first {
                self.buf.push('\n');
            }
        } else if !first {
            self.buf.push_str(", ");
        }
        if !key.is_empty()
            && key
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        {
            self.buf.push_str(key);
        } else {
            self.quoted(key);
        }
        self.buf.push_str(" = ");
        Ok(())
    }
    fn end_map(&mut self) -> Result<()> {
        self.depth = self
            .depth
            .checked_sub(1)
            .ok_or_else(|| self.error("unmatched map delimiter"))?;
        if self.depth > 0 {
            self.buf.push('}');
        } else if !self.buf.is_empty() {
            self.buf.push('\n');
        }
        Ok(())
    }
    fn begin_seq(&mut self) -> Result<()> {
        self.nested()?;
        self.buf.push('[');
        self.depth += 1;
        Ok(())
    }
    fn element(&mut self, first: bool) -> Result<()> {
        if self.depth == 2 {
            if !first {
                self.buf.push(',');
            }
            self.buf.push_str("\n  ");
        } else if !first {
            self.buf.push_str(", ");
        }
        Ok(())
    }
    fn end_seq(&mut self) -> Result<()> {
        if self.depth == 2 && !self.buf.ends_with('[') {
            self.buf.push('\n');
        }
        self.depth = self
            .depth
            .checked_sub(1)
            .ok_or_else(|| self.error("unmatched array delimiter"))?;
        self.buf.push(']');
        Ok(())
    }
}
