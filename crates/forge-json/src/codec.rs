use crate::{
    CompactStr, Decode, Decoder, Deserializer, Encode, Encoder, Error, Result, Serializer,
};
use forge_serde::Kind;
use std::borrow::Cow;
use std::fmt::Write;

// Small values in large inputs can share a single allocation for the result.
// Read at most one page of elements on the stack, then use their encoded
// width to estimate capacity. Never put this array in a recursive stack frame.
const SAMPLE: usize = 32;

#[inline]
pub(crate) fn sample_worthwhile<T>(bytes: usize) -> bool {
    bytes >= 4096 && std::mem::size_of::<Option<T>>() <= 4096 / SAMPLE
}

#[inline(never)]
pub(crate) fn sample<'de, T: Decode<'de>>(
    d: &mut Decoder<'de>,
    next: impl Fn(&mut Decoder<'de>, usize) -> Result<bool>,
) -> Result<(Vec<T>, bool)> {
    let start = d.offset();
    let mut items: [Option<T>; SAMPLE] = [const { None }; SAMPLE];
    let mut len = 0;
    let mut more = true;
    for slot in &mut items {
        let before = d.offset();
        // Keep the ordered probe in the steady-state loop. The short sample
        // uses the ordinary reader so that its large fast path is emitted once.
        *slot = Some(T::deserialize(d)?);
        len += 1;
        more = next(d, before)?;
        if !more {
            break;
        }
    }
    // Include 12.5% headroom. Limit speculation even if the first
    // elements are unusually small relative to the rest of the input.
    let mut capacity = len;
    if more {
        let consumed = (d.offset() - start).max(1);
        let left = d.text.len() - d.offset();
        let estimate = left.saturating_mul(SAMPLE + SAMPLE / 8) / consumed;
        let limit = (16 << 20) / std::mem::size_of::<T>().max(1);
        capacity += estimate.min(limit);
    }
    let mut out = Vec::with_capacity(capacity);
    out.extend(items.into_iter().flatten());
    Ok((out, more))
}

#[inline(always)]
fn next_item(d: &mut Decoder<'_>) -> bool {
    if d.eat(b',') {
        return true;
    }
    d.ws();
    d.eat(b',')
}

impl<'de> Deserializer<'de> for Decoder<'de> {
    fn source(&self) -> &'de [u8] {
        self.text
    }
    fn offset(&self) -> usize {
        self.pos
    }
    #[inline]
    fn kind(&mut self) -> Result<Kind> {
        match self.peek() {
            b'n' => Ok(Kind::Null),
            b't' | b'f' => Ok(Kind::Bool),
            b'"' => Ok(Kind::String),
            b'[' => Ok(Kind::Seq),
            b'{' => Ok(Kind::Map),
            b'-' | b'0'..=b'9' => Ok(Kind::Number),
            _ => Err(self.error("expected value")),
        }
    }
    fn null(&mut self) -> Result<()> {
        self.literal(b"null")
    }
    fn boolean(&mut self) -> Result<bool> {
        match self.peek() {
            b't' => {
                self.literal(b"true")?;
                Ok(true)
            }
            b'f' => {
                self.literal(b"false")?;
                Ok(false)
            }
            _ => Err(self.error("expected boolean")),
        }
    }
    #[inline]
    fn number(&mut self) -> Result<Cow<'de, str>> {
        self.number().map(Cow::Borrowed)
    }
    #[inline]
    fn string(&mut self) -> Result<Cow<'de, str>> {
        self.string()
    }
    #[inline]
    fn compact(&mut self) -> Result<CompactStr> {
        self.compact()
    }
    #[inline(always)]
    fn compact_text(&mut self, text: &str) -> CompactStr {
        self.compact_text(text)
    }
    #[inline]
    fn begin_map(&mut self) -> Result<()> {
        self.begin(b'{')
    }
    #[inline]
    fn next_key(&mut self, first: &mut bool) -> Result<Option<Cow<'de, str>>> {
        self.next_key(first)
    }
    #[inline]
    fn begin_seq(&mut self) -> Result<()> {
        self.begin(b'[')
    }
    #[inline]
    fn element(&mut self, first: &mut bool) -> Result<bool> {
        self.more(first, b']')
    }
    #[inline]
    fn raw_json(&mut self) -> Result<&'de str> {
        self.raw()
    }
    #[inline]
    fn skip(&mut self) -> Result<()> {
        self.skip()
    }
    #[inline(always)]
    fn ordered<T>(
        &mut self,
        keys: &[&str],
        read: impl FnOnce(&mut Self, &[&str]) -> Option<T>,
    ) -> Option<T> {
        self.ordered(keys, read)
    }
    #[inline(always)]
    fn ordered_field(
        &mut self,
        key: &str,
        keys: &[&str],
        first: bool,
    ) -> Option<(&'de [u8], usize)> {
        self.ordered_field(key, keys, first)
    }
    fn sequence<T: Decode<'de>>(&mut self) -> Result<Vec<T>> {
        let d = self;
        d.begin(b'[')?;
        let mut more = d.peek() != b']';
        let mut v = Vec::new();
        if more && d.depth == 1 && sample_worthwhile::<T>(d.text.len() - d.pos) {
            (v, more) = sample(d, |d, _| Ok(next_item(d)))?;
        }
        while more {
            v.push(T::read(d)?);
            more = next_item(d);
        }
        d.end(b']')?;
        Ok(v)
    }
}

impl Serializer for Encoder {
    fn error(&self, message: &'static str) -> Error {
        self.error(message)
    }
    fn null(&mut self) -> Result<()> {
        self.raw("null");
        Ok(())
    }
    fn boolean(&mut self, value: bool) -> Result<()> {
        self.raw(if value { "true" } else { "false" });
        Ok(())
    }
    fn signed(&mut self, value: i128) -> Result<()> {
        write!(self.buf, "{value}").unwrap();
        Ok(())
    }
    fn unsigned(&mut self, value: u128) -> Result<()> {
        write!(self.buf, "{value}").unwrap();
        Ok(())
    }
    fn raw_json(&mut self, value: &str) -> Result<()> {
        self.raw(value);
        Ok(())
    }
    fn number_text(&mut self, token: &str) -> Result<()> {
        // Keep arbitrary precision, negative zero and the exact exponent.
        // Data::Number is public, so validate the whole token before copying.
        if Decoder::new(token).number() == Ok(token) {
            self.raw(token);
            Ok(())
        } else {
            forge_serde::serialize_number(self, token)
        }
    }
    fn float(&mut self, value: f64, repr: std::fmt::Arguments<'_>) -> Result<()> {
        if !value.is_finite() {
            return Err(self.error("non-finite float"));
        }
        self.buf.write_fmt(repr).unwrap();
        Ok(())
    }
    #[inline(always)]
    fn string(&mut self, value: &str) -> Result<()> {
        self.string(value);
        Ok(())
    }
    #[inline(always)]
    fn begin_map(&mut self) -> Result<()> {
        self.raw("{");
        Ok(())
    }
    #[inline]
    fn key(&mut self, key: &str, first: bool) -> Result<()> {
        if !first {
            self.raw(",");
        }
        self.key(key);
        Ok(())
    }
    #[inline(always)]
    fn field(&mut self, _: &'static str, literal: &'static str, first: bool) -> Result<()> {
        if !first {
            self.raw(",");
        }
        self.raw(literal);
        Ok(())
    }
    #[inline(always)]
    fn end_map(&mut self) -> Result<()> {
        self.raw("}");
        Ok(())
    }
    fn begin_seq(&mut self) -> Result<()> {
        self.raw("[");
        Ok(())
    }
    fn element(&mut self, first: bool) -> Result<()> {
        if !first {
            self.raw(",");
        }
        Ok(())
    }
    fn end_seq(&mut self) -> Result<()> {
        self.raw("]");
        Ok(())
    }
    fn sequence<T: Encode>(&mut self, values: &[T]) -> Result<()> {
        let out = self;
        // Give a fresh top-level buffer room for the first item and
        // subsequent punctuation. The first encoded item refines this
        // estimate before the rest of the slice is written.
        if values.len() > 8 && out.buf.capacity() == 0 {
            let width = std::mem::size_of::<T>().clamp(3, 128);
            let bytes = values.len().saturating_mul(width + width / 4 + 1);
            out.buf.reserve(bytes.min(16 << 20));
        }
        out.buf.push('[');
        if let Some((head, tail)) = values.split_first() {
            let start = out.buf.len();
            head.encode(out)?;
            // Estimate future writes using only one element. Cap the estimate:
            // a single very large first element must not dictate the allocation.
            let estimate = (out.buf.len() - start + 1).min(256);
            if tail.len() > 8 {
                out.buf
                    .reserve(tail.len().saturating_mul(estimate).min(16 << 20));
            }
            for item in tail {
                out.buf.push(',');
                item.encode(out)?;
            }
        }
        out.buf.push(']');
        Ok(())
    }
}
