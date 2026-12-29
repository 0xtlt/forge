use crate::{scan, CompactStr, Decode, Error, Result, Segment};
use std::borrow::Cow;

pub(crate) const MAX_DEPTH: u8 = 128;

/// A single JSON text. Any non-whitespace suffix is an error.
#[inline]
pub fn from_str<'de, T: Decode<'de>>(s: &'de str) -> Result<T> {
    let mut d = Decoder::new(s);
    let value = T::read(&mut d)?;
    d.finish()?;
    Ok(value)
}

#[inline]
pub fn from_slice<'de, T: Decode<'de>>(s: &'de [u8]) -> Result<T> {
    let mut d = Decoder::from_bytes(s);
    let value = T::read(&mut d)?;
    d.finish()?;
    Ok(value)
}

/// Read whitespace-separated JSON texts, including newline-delimited JSON.
/// The decoder and its small string cache live for this call only.
pub fn from_stream<'de, T: Decode<'de>>(s: &'de str) -> Result<Vec<T>> {
    use crate::codec::{sample, sample_worthwhile};
    #[inline]
    fn next(d: &mut Decoder<'_>, start: usize) -> Result<bool> {
        if d.pos == start {
            return Err(d.error("expected a value"));
        }
        let end = d.pos;
        d.ws();
        if d.pos == end && end < d.text.len() {
            return Err(d.error("expected whitespace between texts"));
        }
        Ok(d.pos < d.text.len())
    }
    let mut d = Decoder::new(s);
    d.ws();
    let mut more = d.pos < s.len();
    let mut values = Vec::new();
    if more && sample_worthwhile::<T>(s.len() - d.pos) {
        (values, more) = sample(&mut d, next)?;
    }
    while more {
        let start = d.pos;
        values.push(T::read(&mut d)?);
        more = next(&mut d, start)?;
    }
    Ok(values)
}

/// Validate syntax, including ignored keys, strings and number grammar.
/// A valid number need not be representable by a machine float.
pub fn validate(input: &[u8]) -> Result<()> {
    let mut d = Decoder::from_bytes(input);
    d.skip()?;
    d.finish()
}

/// Return the exact, validated JSON spelling of one object member. The
/// slice borrows the input. Duplicate matches are rejected. The rest of the
/// object is checked even when the requested member is found immediately.
pub fn get_raw<'de>(input: &'de [u8], name: &str) -> Result<Option<&'de str>> {
    let mut d = Decoder::from_bytes(input);
    d.begin(b'{')?;
    let value = d.member(name, &[])?;
    d.finish()?;
    Ok(value)
}

/// A cursor that validates each UTF-8 string as it is consumed. Never reads past the input or requires padding.
pub struct Decoder<'de> {
    pub(crate) text: &'de [u8],
    pub(crate) pos: usize,
    pub(crate) depth: u8,
    recent: [Option<CompactStr>; 4],
    next: usize,
}

impl<'de> Decoder<'de> {
    #[inline]
    pub fn new(text: &'de str) -> Self {
        Self::from_bytes(text.as_bytes())
    }
    #[inline]
    pub(crate) fn from_bytes(text: &'de [u8]) -> Self {
        Self {
            text,
            pos: 0,
            depth: 0,
            recent: [const { None }; 4],
            next: 0,
        }
    }
    pub fn offset(&self) -> usize {
        self.pos
    }

    #[cold]
    pub fn error(&self, message: &'static str) -> Error {
        Error::at(self.text, self.pos, message)
    }

    #[inline]
    fn utf8(&self, start: usize, end: usize) -> Result<&'de str> {
        std::str::from_utf8(&self.text[start..end])
            .map_err(|e| Error::at(self.text, start + e.valid_up_to(), "invalid UTF-8"))
    }

    #[inline]
    fn rest(&self) -> &'de [u8] {
        &self.text[self.pos..]
    }
    #[inline]
    fn byte(&self) -> u8 {
        self.text.get(self.pos).copied().unwrap_or(0xff)
    }
    #[inline(always)]
    pub(crate) fn ws(&mut self) {
        if self.byte() <= b' ' {
            self.pos += scan::whitespace(self.rest());
        }
    }
    #[inline]
    pub(crate) fn peek(&mut self) -> u8 {
        self.ws();
        self.byte()
    }
    #[inline]
    pub(crate) fn eat(&mut self, b: u8) -> bool {
        if self.byte() == b {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    #[inline]
    pub fn expect(&mut self, b: u8) -> Result<()> {
        self.ws();
        if b.is_ascii() && self.eat(b) {
            Ok(())
        } else {
            Err(self.error(match b {
                b':' => "expected ':'",
                b',' => "expected ','",
                b'{' => "expected '{'",
                b'}' => "expected '}'",
                b'[' => "expected '['",
                b']' => "expected ']'",
                b'"' => "expected string",
                _ => "unexpected token",
            }))
        }
    }

    pub fn finish(&mut self) -> Result<()> {
        self.ws();
        if self.pos == self.text.len() {
            Ok(())
        } else {
            Err(self.error("trailing data"))
        }
    }

    pub(crate) fn literal(&mut self, word: &[u8]) -> Result<()> {
        self.ws();
        for &b in word {
            if !self.eat(b) {
                return Err(self.error("invalid literal"));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn begin(&mut self, open: u8) -> Result<()> {
        if self.depth == MAX_DEPTH {
            return Err(self.error("nesting limit exceeded"));
        }
        self.expect(open)?;
        self.depth += 1;
        Ok(())
    }
    #[inline]
    pub fn end(&mut self, close: u8) -> Result<()> {
        self.expect(close)?;
        self.depth = self
            .depth
            .checked_sub(1)
            .ok_or_else(|| self.error("unmatched delimiter"))?;
        Ok(())
    }

    #[inline]
    pub(crate) fn more(&mut self, first: &mut bool, close: u8) -> Result<bool> {
        if self.peek() == close {
            self.pos += 1;
            self.depth = self
                .depth
                .checked_sub(1)
                .ok_or_else(|| self.error("unmatched delimiter"))?;
            return Ok(false);
        }
        if !*first {
            self.expect(b',')?;
        }
        *first = false;
        Ok(true)
    }

    #[inline]
    pub fn next_key(&mut self, first: &mut bool) -> Result<Option<Cow<'de, str>>> {
        if !self.more(first, b'}')? {
            return Ok(None);
        }
        let key = self.string()?;
        self.expect(b':')?;
        Ok(Some(key))
    }

    #[inline]
    fn string_start(&mut self) -> Result<usize> {
        self.expect(b'"')?;
        let start = self.pos;
        self.pos += scan::string_boundary(self.rest());
        Ok(start)
    }

    #[inline]
    pub fn string(&mut self) -> Result<Cow<'de, str>> {
        let start = self.string_start()?;
        if self.eat(b'"') {
            return Ok(Cow::Borrowed(self.utf8(start, self.pos - 1)?));
        }
        let mut out = String::new();
        self.escaped(start, Some(|s: &str| out.push_str(s)))?;
        Ok(Cow::Owned(out))
    }

    #[inline]
    pub(crate) fn compact(&mut self) -> Result<CompactStr> {
        let start = self.string_start()?;
        if self.eat(b'"') {
            let value = self.utf8(start, self.pos - 1)?;
            return Ok(self.compact_text(value));
        }
        self.compact_escaped(start)
    }

    // Count decoded bytes, so even six-byte escapes and surrogate pairs
    // cost no allocation if the resulting string fits inline. Each chunk
    // is a whole UTF-8 string and cannot split a code point.
    fn compact_escaped(&mut self, start: usize) -> Result<CompactStr> {
        let mut buf = [0; CompactStr::INLINE_CAPACITY];
        let mut used = 0;
        let mut spill = String::new();
        self.escaped(
            start,
            Some(|chunk: &str| {
                if !spill.is_empty() {
                    spill.push_str(chunk);
                } else if chunk.len() <= buf.len() - used {
                    buf[used..used + chunk.len()].copy_from_slice(chunk.as_bytes());
                    used += chunk.len();
                } else {
                    spill.reserve(used + chunk.len());
                    spill.push_str(std::str::from_utf8(&buf[..used]).unwrap());
                    spill.push_str(chunk);
                }
            }),
        )?;
        if spill.is_empty() {
            Ok(CompactStr::from(std::str::from_utf8(&buf[..used]).unwrap()))
        } else {
            Ok(self.shared(&spill))
        }
    }

    #[inline(always)]
    pub(crate) fn compact_text(&mut self, value: &str) -> CompactStr {
        if value.len() <= CompactStr::INLINE_CAPACITY {
            value.into()
        } else {
            self.shared(value)
        }
    }

    /// Probe an object in declaration order. Commit the position only after
    /// matching every literal and the closing brace. Extra fields must be
    /// checked for duplicates and validated. Reordering, escaped names or
    /// other spellings fall back to the general typed reader.
    #[doc(hidden)]
    #[inline(always)]
    pub fn ordered<T>(
        &mut self,
        prefixes: &[&str],
        fields: impl FnOnce(&mut Self, &[&str]) -> Option<T>,
    ) -> Option<T> {
        if self.depth == MAX_DEPTH {
            return None;
        }
        let saved = self.pos;
        let result = fields(self, prefixes).and_then(|values| {
            while !self.eat(b'}') {
                self.skip_extra(prefixes)?;
            }
            Some(values)
        });
        if result.is_none() {
            self.pos = saved;
        }
        result
    }

    // Each prefix is a literal at the call site. The compiler can compare
    // fixed-size blocks directly instead of looping over field names.
    #[doc(hidden)]
    #[inline(always)]
    pub fn ordered_field(
        &mut self,
        prefix: &str,
        prefixes: &[&str],
        first: bool,
    ) -> Option<(&'de [u8], usize)> {
        loop {
            if let Some(text) = self.rest().strip_prefix(prefix.as_bytes()) {
                let n = scan::ascii_boundary(text);
                if text.get(n) != Some(&b'"') {
                    return None;
                }
                self.pos += prefix.len() + n + 1;
                return Some((text, n));
            }
            if first {
                return None;
            }
            self.skip_extra(prefixes)?;
        }
    }

    // Only skip unescaped, unrecognized names. On duplicates, reordered or
    // escaped fields the general parser restarts at the opening brace.
    fn skip_extra(&mut self, prefixes: &[&str]) -> Option<()> {
        self.rest().strip_prefix(b",\"")?;
        self.pos += 2;
        let n = scan::ascii_boundary(self.rest());
        let key = &self.rest()[..n];
        if prefixes
            .iter()
            .any(|s| s.len() == n + 5 && &s.as_bytes()[2..2 + n] == key)
        {
            return None;
        }
        self.pos += n;
        self.rest().strip_prefix(b"\":")?;
        self.pos += 2;
        self.skip_value((MAX_DEPTH - 1).checked_sub(self.depth)?)
            .ok()
    }

    // A small ring of recently allocated strings shares repeating categories
    // even when different long names alternate. No hash table or global state.
    fn shared(&mut self, value: &str) -> CompactStr {
        if value.len() > 4096 {
            return CompactStr::from(value);
        }
        for item in self.recent.iter().flatten() {
            if item == value {
                return item.clone();
            }
        }
        let result = CompactStr::from(value);
        self.recent[self.next] = Some(result.clone());
        self.next = (self.next + 1) % self.recent.len();
        result
    }

    #[inline(always)]
    fn skip_string_body(&mut self) -> Result<()> {
        let start = self.pos;
        self.pos += scan::ascii_boundary(self.rest());
        if self.eat(b'"') {
            return Ok(());
        }
        self.skip_special(start)
    }

    fn skip_special(&mut self, start: usize) -> Result<()> {
        while self.byte() == b'\\'
            && matches!(
                self.rest().get(1),
                Some(b'"' | b'/' | b'\\' | b'n' | b'r' | b't' | b'b' | b'f')
            )
        {
            self.pos += 2;
            self.pos += scan::ascii_boundary(self.rest());
            if self.eat(b'"') {
                return Ok(());
            }
        }
        self.escaped::<fn(&str)>(start, None)
    }

    fn escaped<F: FnMut(&str)>(&mut self, mut start: usize, mut out: Option<F>) -> Result<()> {
        loop {
            if let Some(s) = &mut out {
                s(self.utf8(start, self.pos)?);
            } else if self.byte() >= 128 && self.pos < self.text.len() {
                let high = self.pos;
                self.pos += scan::string_boundary(self.rest());
                self.utf8(high, self.pos)?;
            }
            if self.eat(b'"') {
                return Ok(());
            }
            if !self.eat(b'\\') {
                return Err(self.error(if self.pos == self.text.len() {
                    "unterminated string"
                } else {
                    "control character in string"
                }));
            }
            let ch = match self.byte() {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\x08',
                b'f' => '\x0c',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    self.pos += 1;
                    let first = self.hex4()?;
                    let code = match first {
                        0xd800..=0xdbff => {
                            if !self.eat(b'\\') || !self.eat(b'u') {
                                return Err(self.error("missing low surrogate"));
                            }
                            let low = self.hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err(Error::at(
                                    self.text,
                                    self.pos - 4,
                                    "invalid low surrogate",
                                ));
                            }
                            0x10000 + ((first - 0xd800) << 10) + low - 0xdc00
                        }
                        0xdc00..=0xdfff => {
                            return Err(Error::at(
                                self.text,
                                self.pos - 4,
                                "unexpected low surrogate",
                            ))
                        }
                        _ => first,
                    };
                    if let Some(s) = &mut out {
                        s(char::from_u32(code).unwrap().encode_utf8(&mut [0; 4]));
                    }
                    start = self.pos;
                    self.pos += if out.is_some() {
                        scan::string_boundary(self.rest())
                    } else {
                        scan::ascii_boundary(self.rest())
                    };
                    continue;
                }
                _ => return Err(self.error("invalid escape")),
            };
            self.pos += 1;
            if let Some(s) = &mut out {
                s(ch.encode_utf8(&mut [0; 4]));
            }
            start = self.pos;
            self.pos += if out.is_some() {
                scan::string_boundary(self.rest())
            } else {
                scan::ascii_boundary(self.rest())
            };
        }
    }

    fn hex4(&mut self) -> Result<u32> {
        let mut n = 0;
        for _ in 0..4 {
            let b = self.byte();
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(self.error("expected hexadecimal digit")),
            };
            self.pos += 1;
            n = n * 16 + u32::from(digit);
        }
        Ok(n)
    }

    fn digits(&mut self) -> Result<()> {
        let start = self.pos;
        while self.byte().is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            Err(self.error("expected digit"))
        } else {
            Ok(())
        }
    }

    pub(crate) fn number(&mut self) -> Result<&'de str> {
        self.ws();
        let start = self.pos;
        self.eat(b'-');
        if self.eat(b'0') {
            if self.byte().is_ascii_digit() {
                return Err(self.error("leading zero"));
            }
        } else {
            self.digits()?;
        }
        if self.eat(b'.') {
            self.digits()?;
        }
        if self.eat(b'e') || self.eat(b'E') {
            if !self.eat(b'-') {
                self.eat(b'+');
            }
            self.digits()?;
        }
        self.utf8(start, self.pos)
    }

    // Compare decoded chunks in place, even for escaped keys. Continue
    // validating escapes and UTF-8 after the first mismatch.
    fn key_matches(&mut self, name: &str) -> Result<bool> {
        let start = self.string_start()?;
        if self.eat(b'"') {
            return Ok(self.utf8(start, self.pos - 1)? == name);
        }
        let mut rest = Some(name);
        self.escaped(
            start,
            Some(|part: &str| {
                rest = rest.and_then(|s| s.strip_prefix(part));
            }),
        )?;
        Ok(rest == Some(""))
    }

    fn member(&mut self, name: &str, tail: &[Segment<'_>]) -> Result<Option<&'de str>> {
        let mut first = true;
        let mut seen = false;
        let mut found = None;
        while self.more(&mut first, b'}')? {
            let matches = self.key_matches(name)?;
            self.expect(b':')?;
            if matches {
                // A repeated prefix is ambiguous even if the remaining
                // path was absent from the first occurrence.
                if seen {
                    return Err(self.error("duplicate requested field"));
                }
                seen = true;
                found = self.select(tail)?;
            } else {
                self.skip()?;
            }
        }
        Ok(found)
    }

    pub(crate) fn select(&mut self, path: &[Segment<'_>]) -> Result<Option<&'de str>> {
        match path {
            [] => self.raw().map(Some),
            [Segment::Key(name), tail @ ..] if self.peek() == b'{' => {
                self.begin(b'{')?;
                self.member(name, tail)
            }
            [Segment::Index(wanted), tail @ ..] if self.peek() == b'[' => {
                self.begin(b'[')?;
                let mut first = true;
                let mut index = 0;
                let mut found = None;
                while self.more(&mut first, b']')? {
                    if index == *wanted {
                        found = self.select(tail)?;
                    } else {
                        self.skip()?;
                    }
                    index += 1;
                }
                Ok(found)
            }
            _ => {
                self.skip()?;
                Ok(None)
            }
        }
    }

    /// Borrow the next raw value after fully validating it.
    pub fn raw(&mut self) -> Result<&'de str> {
        self.ws();
        let start = self.pos;
        self.skip()?;
        self.utf8(start, self.pos)
    }

    /// Skip one complete value. Escaped keys and values are validated in place.
    pub fn skip(&mut self) -> Result<()> {
        self.skip_value(MAX_DEPTH - self.depth)
    }

    #[inline(always)]
    fn skip_value(&mut self, remaining: u8) -> Result<()> {
        match self.peek() {
            b'"' => {
                self.pos += 1;
                self.skip_string_body()
            }
            b'{' => self.skip_group::<true>(remaining),
            b'[' => self.skip_group::<false>(remaining),
            b'n' if self.rest().starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            b't' if self.rest().starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            b'f' if self.rest().starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            b'1'..=b'9' => {
                let start = self.pos;
                // Each byte must be >= '0' (subtraction) and <= '9'
                // (addition). The first invalid lane cannot be hidden
                // by a carry or borrow from an earlier valid digit.
                if self.rest().first_chunk::<8>().is_some_and(|b| {
                    let x = u64::from_le_bytes(*b);
                    (x.wrapping_add(0x4646_4646_4646_4646) | x.wrapping_sub(0x3030_3030_3030_3030))
                        & 0x8080_8080_8080_8080
                        == 0
                }) {
                    self.pos += 8;
                } else {
                    self.pos += 1;
                }
                while self.byte().is_ascii_digit() {
                    self.pos += 1;
                }
                if matches!(self.byte(), b'.' | b'E' | b'e') {
                    self.pos = start;
                    self.number()?;
                }
                Ok(())
            }
            b'-' | b'0' => self.number().map(|_| ()),
            _ => Err(self.error("expected value")),
        }
    }

    // Consume a run of simple string members. True means we finished a
    // value. False leaves the cursor just after the colon of the last key.
    #[inline(always)]
    fn skip_members(&mut self) -> Result<bool> {
        let mut rest = self.rest();
        loop {
            let Some(key) = rest.strip_prefix(b"\"") else {
                self.pos = self.text.len() - rest.len();
                self.expect(b'"')?;
                self.skip_string_body()?;
                self.expect(b':')?;
                return Ok(false);
            };
            let end = &key[scan::ascii_boundary(key)..];
            if let Some(value) = end.strip_prefix(b"\":") {
                if let Some(text) = value.strip_prefix(b"\"") {
                    let after = &text[scan::ascii_boundary(text)..];
                    if let Some(next) = after.strip_prefix(b"\",") {
                        rest = next;
                        continue;
                    }
                    self.pos = self.text.len() - after.len();
                    if !self.eat(b'"') {
                        self.skip_special(self.text.len() - text.len())?;
                    }
                    return Ok(true);
                }
                self.pos = self.text.len() - value.len();
            } else {
                self.pos = self.text.len() - end.len();
                if !self.eat(b'"') {
                    self.skip_special(self.text.len() - key.len())?;
                }
                self.expect(b':')?;
            }
            return Ok(false);
        }
    }

    // Only containers recurse. A string leaf is scanned in the same frame
    // as its key, without building any intermediate Rust value.
    fn skip_group<const OBJECT: bool>(&mut self, remaining: u8) -> Result<()> {
        if remaining == 0 {
            return Err(self.error("nesting limit exceeded"));
        }
        self.pos += 1;
        let close = if OBJECT { b'}' } else { b']' };
        if self.peek() == close {
            self.pos += 1;
            return Ok(());
        }
        loop {
            if !OBJECT || !self.skip_members()? {
                self.skip_value(remaining - 1)?;
            }
            if self.eat(b',') {
                continue;
            }
            self.ws();
            if self.eat(close) {
                return Ok(());
            }
            if !self.eat(b',') {
                return Err(self.error("expected ',' or closing delimiter"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaped_key_comparison_checks_every_chunk_and_the_end() {
        let input = r#""a\tb\u0063🚀""#;
        for key in ["a\tbc🚀", "a", "a\tbc", "a\tbc🚀x", "a\tb🚀", ""] {
            let mut reader = Decoder::new(input);
            assert_eq!(reader.key_matches(key).unwrap(), key == "a\tbc🚀");
            reader.finish().unwrap();
        }
        let mut reader = Decoder::new(r#""other\n\uD800""#);
        assert!(reader.key_matches("key").is_err());
    }
}
