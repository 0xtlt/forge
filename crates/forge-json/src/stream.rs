use crate::{Decoder, Deserialize, Result};
use std::iter::FusedIterator;
use std::marker::PhantomData;

/// Decode successive JSON texts, including NDJSON and adjacent objects.
/// Numbers and literals need a separator before another number or literal.
/// Each call reads one value. A syntax or type error ends the stream.
///
/// ```
/// let mut names = forge_json::stream::<&str>("\"Ada\"\n\"Lin\"");
/// assert_eq!(names.next().transpose()?, Some("Ada"));
/// assert_eq!(names.byte_offset(), 5);
/// # Ok::<_, forge_json::Error>(())
/// ```
pub fn stream<'de, T: Deserialize<'de>>(s: &'de str) -> JsonStream<'de, T> {
    stream_slice(s.as_bytes())
}

/// Like [`stream`], validating UTF-8 only as values are consumed.
pub fn stream_slice<'de, T: Deserialize<'de>>(bytes: &'de [u8]) -> JsonStream<'de, T> {
    JsonStream {
        decoder: Decoder::from_bytes(bytes),
        done: false,
        item: PhantomData,
    }
}

/// Iterate over a single JSON array. Checks the opening bracket immediately.
/// Exhaust the iterator to check the closing bracket and trailing input.
///
/// ```
/// let mut ids = forge_json::stream_array::<u32>("[1, 2, 3]")?;
/// assert_eq!(ids.next().transpose()?, Some(1));
/// assert_eq!(ids.next().transpose()?, Some(2));
/// # Ok::<_, forge_json::Error>(())
/// ```
pub fn stream_array<'de, T: Deserialize<'de>>(s: &'de str) -> Result<JsonArrayStream<'de, T>> {
    stream_array_slice(s.as_bytes())
}

/// Byte-slice version of [`stream_array`]. Elements can borrow from the input.
pub fn stream_array_slice<'de, T: Deserialize<'de>>(
    bytes: &'de [u8],
) -> Result<JsonArrayStream<'de, T>> {
    let mut inner = stream_slice(bytes);
    inner.decoder.begin(b'[')?;
    Ok(JsonArrayStream { inner, first: true })
}

/// A lazy sequence of values borrowed from a JSON input. See [`stream`].
pub struct JsonStream<'de, T> {
    decoder: Decoder<'de>,
    done: bool,
    item: PhantomData<fn() -> T>,
}

/// Lazy elements of a single JSON array. See [`stream_array`].
pub struct JsonArrayStream<'de, T> {
    inner: JsonStream<'de, T>,
    first: bool,
}

pub(crate) fn self_delimited(first: u8) -> bool {
    matches!(first, b'{' | b'[' | b'"')
}

pub(crate) fn scalar_boundary(byte: u8, array: bool) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
        || if array {
            matches!(byte, b',' | b']')
        } else {
            self_delimited(byte)
        }
}

impl<'de, T: Deserialize<'de>> JsonStream<'de, T> {
    /// Number of bytes consumed, including any leading whitespace.
    pub fn byte_offset(&self) -> usize {
        self.decoder.offset()
    }

    fn read(&mut self, array: Option<&mut bool>) -> Result<Option<T>> {
        let d = &mut self.decoder;
        let in_array = array.is_some();
        if let Some(first) = array {
            if !d.more(first, b']')? {
                d.finish()?;
                return Ok(None);
            }
        }
        d.ws();
        let start = d.pos;
        if !in_array && start == d.text.len() {
            return Ok(None);
        }
        let value = T::read(d)?;
        // A custom deserializer that consumes nothing must not cause a loop.
        if d.pos == start {
            return Err(d.error("expected a value"));
        }
        if !self_delimited(d.text[start])
            && d.text
                .get(d.pos)
                .is_some_and(|&b| !scalar_boundary(b, in_array))
        {
            return Err(d.error(if in_array {
                "expected ',' or ']'"
            } else {
                "expected separator between texts"
            }));
        }
        Ok(Some(value))
    }

    fn advance(&mut self, array: Option<&mut bool>) -> Option<Result<T>> {
        if self.done {
            return None;
        }
        let result = self.read(array);
        self.done = !matches!(result, Ok(Some(_)));
        result.transpose()
    }
}

impl<'de, T: Deserialize<'de>> Iterator for JsonStream<'de, T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        self.advance(None)
    }
}

impl<'de, T: Deserialize<'de>> FusedIterator for JsonStream<'de, T> {}

impl<'de, T: Deserialize<'de>> JsonArrayStream<'de, T> {
    /// Number of bytes consumed, including the opening bracket.
    pub fn byte_offset(&self) -> usize {
        self.inner.byte_offset()
    }
}

impl<'de, T: Deserialize<'de>> Iterator for JsonArrayStream<'de, T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.advance(Some(&mut self.first))
    }
}

impl<'de, T: Deserialize<'de>> FusedIterator for JsonArrayStream<'de, T> {}
