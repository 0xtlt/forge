use crate::decode::MAX_DEPTH;
use crate::stream::{scalar_boundary, self_delimited};
use crate::{from_slice, Deserialize, Error, Result};
use std::io::{BufRead, ErrorKind};
use std::iter::FusedIterator;
use std::marker::PhantomData;

/// Decode successive owned JSON values from a buffered source. Handles NDJSON,
/// multiline values and adjacent objects. Reuses space for the largest value
/// seen so far. The first I/O or decode error terminates the iterator.
///
/// ```
/// use std::io::Cursor;
/// let input = Cursor::new(b"1\n2\n3");
/// let mut ids = forge_json::stream_reader::<u64, _>(input);
/// assert_eq!(ids.next().transpose()?, Some(1));
/// # Ok::<_, forge_json::Error>(())
/// ```
pub fn stream_reader<T: for<'de> Deserialize<'de>, R: BufRead>(
    reader: R,
) -> JsonReaderStream<T, R> {
    JsonReaderStream {
        reader,
        buffer: Vec::new(),
        position: Position {
            offset: 0,
            line: 1,
            column: 1,
        },
        mode: Mode::Values,
        item: PhantomData,
    }
}

/// Read the opening bracket of one JSON array and iterate over owned elements.
/// Exhaust the iterator to check the closing bracket and trailing input.
///
/// ```
/// let input = b"[1, 2]".as_slice();
/// let mut values = forge_json::stream_array_reader::<u8, _>(input)?;
/// assert_eq!(values.next().transpose()?, Some(1));
/// assert_eq!(values.next().transpose()?, Some(2));
/// assert!(values.next().is_none());
/// # Ok::<_, forge_json::Error>(())
/// ```
pub fn stream_array_reader<T: for<'de> Deserialize<'de>, R: BufRead>(
    reader: R,
) -> Result<JsonReaderStream<T, R>> {
    let mut stream = stream_reader(reader);
    if stream.peek()? != Some(b'[') {
        return Err(stream.position.error("expected '['"));
    }
    stream.consume(b'[');
    stream.mode = Mode::First;
    Ok(stream)
}

/// An iterator returned by [`stream_reader`] or [`stream_array_reader`].
pub struct JsonReaderStream<T, R> {
    reader: R,
    buffer: Vec<u8>,
    position: Position,
    mode: Mode,
    item: PhantomData<fn() -> T>,
}

#[derive(PartialEq)]
enum Mode {
    Values,
    First,
    AfterElement,
    Done,
}

#[derive(Clone, Copy)]
struct Position {
    offset: usize,
    line: usize,
    column: usize,
}

impl Position {
    fn advance(&mut self, byte: u8) {
        self.offset += 1;
        if byte == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
    }

    fn error(self, message: &'static str) -> Error {
        Error {
            offset: self.offset,
            line: self.line,
            column: self.column,
            message,
        }
    }

    fn absolute(self, mut error: Error) -> Error {
        if error.line == 1 {
            error.column += self.column - 1;
        }
        error.line += self.line - 1;
        error.offset += self.offset;
        error
    }
}

// State survives a buffer refill, including a split immediately after a
// backslash. Count the enclosing array against the same limit as Decoder.
struct Delimiters {
    closes: [u8; MAX_DEPTH as usize],
    depth: usize,
    quoted: bool,
    escaped: bool,
}

impl Delimiters {
    fn new(array: bool) -> Self {
        Self {
            closes: [0; MAX_DEPTH as usize],
            depth: usize::from(array),
            quoted: false,
            escaped: false,
        }
    }

    fn push(&mut self, byte: u8) -> std::result::Result<(), &'static str> {
        if self.quoted {
            if byte < b' ' {
                return Err("control character in string");
            }
            if self.escaped {
                self.escaped = false;
            } else if byte == b'\\' {
                self.escaped = true;
            } else if byte == b'"' {
                self.quoted = false;
            }
        } else {
            match byte {
                b'"' => self.quoted = true,
                b'{' | b'[' => {
                    let close = self
                        .closes
                        .get_mut(self.depth)
                        .ok_or("nesting limit exceeded")?;
                    *close = if byte == b'{' { b'}' } else { b']' };
                    self.depth += 1;
                }
                b'}' | b']' => {
                    self.depth = self.depth.checked_sub(1).ok_or("unmatched delimiter")?;
                    if self.closes[self.depth] != byte {
                        return Err("mismatched delimiter");
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl<T, R: BufRead> JsonReaderStream<T, R> {
    /// Number of bytes consumed from the buffered source.
    pub fn byte_offset(&self) -> usize {
        self.position.offset
    }

    fn consume(&mut self, byte: u8) {
        self.reader.consume(1);
        self.position.advance(byte);
    }

    // Consume whitespace without storing it, even across many buffers.
    fn peek(&mut self) -> Result<Option<u8>> {
        loop {
            let bytes = match self.reader.fill_buf() {
                Ok([]) => return Ok(None),
                Ok(bytes) => bytes,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return Err(self.position.error("I/O error reading JSON")),
            };
            let n = crate::scan::whitespace(bytes);
            for &byte in &bytes[..n] {
                self.position.advance(byte);
            }
            let next = bytes.get(n).copied();
            self.reader.consume(n);
            if next.is_some() {
                return Ok(next);
            }
        }
    }

    // Only locate the boundary here. The ordinary decoder checks syntax,
    // escapes and UTF-8 once the complete byte sequence is available.
    fn frame(&mut self, first: u8) -> Result<()> {
        self.buffer.clear();
        let scalar = !self_delimited(first);
        let array = self.mode != Mode::Values;
        let mut delimiters = Delimiters::new(array);
        loop {
            let bytes = match self.reader.fill_buf() {
                Ok([]) => return Ok(()),
                Ok(bytes) => bytes,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return Err(self.position.error("I/O error reading JSON")),
            };
            let mut used = 0;
            let mut complete = false;
            for &byte in bytes {
                if scalar {
                    if scalar_boundary(byte, array) {
                        complete = true;
                        break;
                    }
                    if self_delimited(byte) || matches!(byte, b',' | b']' | b'}' | b':') {
                        self.reader.consume(used);
                        return Err(self.position.error("unexpected delimiter"));
                    }
                } else if let Err(message) = delimiters.push(byte) {
                    self.reader.consume(used);
                    return Err(self.position.error(message));
                }
                used += 1;
                self.position.advance(byte);
                if !scalar && !delimiters.quoted && delimiters.depth == usize::from(array) {
                    complete = true;
                    break;
                }
            }
            self.buffer.extend_from_slice(&bytes[..used]);
            self.reader.consume(used);
            if complete {
                return Ok(());
            }
        }
    }

    fn read(&mut self) -> Result<Option<T>>
    where
        T: for<'de> Deserialize<'de>,
    {
        let mut next = self.peek()?;
        if self.mode == Mode::Values {
            if next.is_none() {
                return Ok(None);
            }
        } else {
            if next == Some(b']') {
                self.consume(b']');
                if self.peek()?.is_some() {
                    return Err(self.position.error("trailing data"));
                }
                return Ok(None);
            }
            if self.mode == Mode::AfterElement {
                if next != Some(b',') {
                    return Err(self.position.error("expected ',' or ']'"));
                }
                self.consume(b',');
                next = self.peek()?;
            }
            self.mode = Mode::AfterElement;
        }
        let Some(first @ (b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b'n' | b'f' | b't')) = next
        else {
            return Err(self.position.error("expected value"));
        };
        let start = self.position;
        self.frame(first)?;
        from_slice(&self.buffer)
            .map(Some)
            .map_err(|e| start.absolute(e))
    }
}

impl<T: for<'de> Deserialize<'de>, R: BufRead> Iterator for JsonReaderStream<T, R> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.mode == Mode::Done {
            return None;
        }
        let result = self.read();
        if !matches!(result, Ok(Some(_))) {
            self.mode = Mode::Done;
        }
        result.transpose()
    }
}

impl<T: for<'de> Deserialize<'de>, R: BufRead> FusedIterator for JsonReaderStream<T, R> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::{self, BufReader, Read};

    const ROW: &[u8] = b"{\"id\":7}\n";
    const COUNT: usize = 100_000;

    struct Rows(usize);

    impl Read for Rows {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let n = out.len().min(COUNT * ROW.len() - self.0);
            for byte in &mut out[..n] {
                *byte = ROW[self.0 % ROW.len()];
                self.0 += 1;
            }
            Ok(n)
        }
    }

    #[test]
    fn reuses_one_record_buffer_for_a_hundred_thousand_objects() {
        let mut rows =
            stream_reader::<BTreeMap<String, u8>, _>(BufReader::with_capacity(7, Rows(0)));
        let mut first = None;
        for _ in 0..COUNT {
            assert_eq!(rows.next().unwrap().unwrap()["id"], 7);
            let allocation = (rows.buffer.as_ptr(), rows.buffer.capacity());
            assert_eq!(*first.get_or_insert(allocation), allocation);
        }
        assert!(rows.next().is_none());
        assert_eq!(rows.byte_offset(), COUNT * ROW.len());
    }
}
