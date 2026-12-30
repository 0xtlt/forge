use crate::{scan, Encode, Error, Result};

#[inline]
pub fn to_string<T: Encode + ?Sized>(value: &T) -> Result<String> {
    let mut out = Encoder::default();
    value.encode(&mut out)?;
    Ok(out.into_string())
}

#[inline]
pub fn to_vec<T: Encode + ?Sized>(value: &T) -> Result<Vec<u8>> {
    to_string(value).map(String::into_bytes)
}

/// An append-only UTF-8 output buffer, reusable between documents.
#[derive(Default)]
pub struct Encoder {
    pub(crate) buf: String,
}

impl Encoder {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: String::with_capacity(capacity),
        }
    }
    pub fn as_str(&self) -> &str {
        &self.buf
    }
    pub fn into_string(self) -> String {
        self.buf
    }
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub fn raw(&mut self, text: &str) {
        self.buf.push_str(text);
    }

    /// Append a quoted string, escaping control characters, quote and backslash.
    #[inline]
    pub fn string(&mut self, s: &str) {
        self.buf.push('"');
        let n = scan::encode_boundary(s.as_bytes());
        if n == s.len() {
            self.buf.push_str(s);
        } else {
            self.escaped(s, n);
        }
        self.buf.push('"');
    }

    fn escaped(&mut self, mut s: &str, mut n: usize) {
        const HEX: &[u8] = b"0123456789abcdef";
        while n < s.len() {
            self.buf.push_str(&s[..n]);
            match s.as_bytes()[n] {
                b'"' => self.buf.push_str("\\\""),
                b'\\' => self.buf.push_str("\\\\"),
                b'\n' => self.buf.push_str("\\n"),
                b'\r' => self.buf.push_str("\\r"),
                b'\t' => self.buf.push_str("\\t"),
                8 => self.buf.push_str("\\b"),
                12 => self.buf.push_str("\\f"),
                b => {
                    self.buf.push_str("\\u00");
                    self.buf.push(HEX[(b >> 4) as usize] as char);
                    self.buf.push(HEX[(b & 15) as usize] as char);
                }
            }
            s = &s[n + 1..];
            n = scan::string_boundary(s.as_bytes());
        }
        self.buf.push_str(s);
    }

    pub fn key(&mut self, name: &str) {
        self.string(name);
        self.buf.push(':');
    }

    #[cold]
    pub fn error(&self, message: &'static str) -> Error {
        Error::at(self.buf.as_bytes(), self.buf.len(), message)
    }
}

/// Render with two spaces per level. Keep scalar spellings and escaped
/// strings intact, including arbitrary precision integer literals.
pub fn to_string_pretty<T: Encode + ?Sized>(value: &T) -> Result<String> {
    let compact = to_string(value)?;
    crate::validate(compact.as_bytes())?;
    let mut out = String::with_capacity(compact.len());
    let mut chars = compact.chars().peekable();
    let mut depth = 0;
    let newline = |s: &mut String, n: usize| {
        s.push('\n');
        for _ in 0..n {
            s.push_str("  ");
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                out.push(c);
                while let Some(x) = chars.next() {
                    out.push(x);
                    if x == '"' {
                        break;
                    }
                    if x == '\\' {
                        if let Some(next) = chars.next() {
                            out.push(next)
                        }
                    }
                }
            }
            '[' | '{' => {
                out.push(c);
                if matches!(chars.peek(), Some(']' | '}')) {
                    out.push(chars.next().unwrap());
                } else {
                    depth += 1;
                    newline(&mut out, depth);
                }
            }
            ']' | '}' => {
                depth -= 1;
                newline(&mut out, depth);
                out.push(c);
            }
            ':' => out.push_str(": "),
            ',' => {
                out.push(',');
                newline(&mut out, depth);
            }
            _ => out.push(c),
        }
    }
    Ok(out)
}
