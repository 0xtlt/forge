use crate::{from_str, Deserialize, Error, Parser, Result};
use std::iter::FusedIterator;
use std::marker::PhantomData;

/// Decode one YAML document per call, with fresh anchors and limits.
/// Explicit empty documents decode as null. Blank lines and comments
/// between documents do not create extra values. The first error ends
/// the stream.
///
/// ```
/// let input = "--- one\n...\n# next\n--- two\n";
/// let mut docs = forge_yaml::stream::<&str>(input);
/// assert_eq!(docs.next().transpose()?, Some("one"));
/// assert_eq!(docs.next().transpose()?, Some("two"));
/// assert!(docs.next().is_none());
/// # Ok::<_, forge_yaml::Error>(())
/// ```
pub fn stream<'de, T: Deserialize<'de>>(s: &'de str) -> YamlStream<'de, T> {
    YamlStream {
        input: s,
        offset: 0,
        item: PhantomData,
    }
}

/// A lazy iterator over documents in a borrowed YAML stream. See [`stream`].
pub struct YamlStream<'de, T> {
    input: &'de str,
    offset: usize,
    item: PhantomData<fn() -> T>,
}

// Check the indicator before searching for the line ending. The next
// document might be a large flow collection on the marker line.
fn marker(s: &str, indicator: &str) -> bool {
    s.strip_prefix(indicator)
        .is_some_and(|tail| tail.is_empty() || tail.starts_with([' ', '\t', '\r', '\n']))
}

// Only a root flow node can continue a quoted scalar at column zero.
// Quotes in plain text, comments and literal blocks are ordinary bytes.
#[derive(Default)]
struct Quotes {
    quote: Option<u8>,
    flow: Vec<u8>,
    adjacent_colon: bool,
    plain: bool,
}

impl Quotes {
    fn line(&mut self, line: &str) {
        let bytes = line.as_bytes();
        let mut i = 0;
        while let Some(&c) = bytes.get(i) {
            i += 1;
            if let Some(q) = self.quote {
                if (q == b'"' && c == b'\\') || (q == b'\'' && c == q && bytes.get(i) == Some(&q)) {
                    // Escaped double-quoted byte or doubled apostrophe.
                    // A final backslash escapes the line break itself.
                    i += 1;
                } else if c == q {
                    self.quote = None;
                    self.adjacent_colon = true;
                }
                continue;
            }
            let in_flow = !self.flow.is_empty();
            if self.plain && !in_flow {
                return;
            }
            let separated = bytes
                .get(i)
                .is_none_or(|b| b.is_ascii_whitespace() || b",[]{}".contains(b));
            match c {
                b' ' | b'\t' => {}
                b'#' if i == 1 || bytes[i - 2].is_ascii_whitespace() => return,
                b'[' | b'{' => {
                    if self.flow.len() > crate::LIMIT {
                        return; // The parser will reject excessive nesting.
                    }
                    self.flow.push(c);
                    self.adjacent_colon = c == b'{';
                    self.plain = false;
                }
                b',' if in_flow => {
                    self.adjacent_colon = self.flow.last() == Some(&b'{');
                    self.plain = false;
                }
                b']' | b'}' if in_flow => {
                    self.flow.pop();
                    self.adjacent_colon = true;
                    self.plain = false;
                }
                // Without separation, ':' starts a plain scalar unless it
                // follows a quoted or collection key, or the key is empty.
                b':' if in_flow && (self.adjacent_colon || separated) => {
                    self.adjacent_colon = false;
                    self.plain = false;
                }
                _ if self.plain => {}
                b'?' if in_flow && separated => {}
                b'!' if bytes.get(i) == Some(&b'<') => {
                    while i < bytes.len() && bytes[i] != b'>' {
                        i += 1;
                    }
                    i += 1;
                }
                b'&' | b'!' => {
                    while bytes
                        .get(i)
                        .is_some_and(|b| !b.is_ascii_whitespace() && !b",[]{}".contains(b))
                    {
                        i += 1;
                    }
                }
                b'\'' | b'"' => self.quote = Some(c),
                _ => {
                    self.adjacent_colon = false;
                    self.plain = true;
                }
            }
        }
    }
}

impl<'de, T: Deserialize<'de>> YamlStream<'de, T> {
    fn read(&mut self) -> Result<Option<T>> {
        let start = self.offset;
        let mut started = false;
        let mut directives = false;
        let mut quotes = Quotes::default();
        if self.input[start..].starts_with('\u{feff}') {
            self.offset += 3;
        }
        while self.offset < self.input.len() {
            let rest = &self.input[self.offset..];
            if started && marker(rest, "---") {
                break;
            }
            if quotes.quote.is_none()
                && rest
                    .strip_prefix('\u{feff}')
                    .is_some_and(|s| marker(s, "---"))
            {
                break;
            }
            let len = rest.find(['\r', '\n']).unwrap_or(rest.len());
            let line = &rest[..len];
            self.offset += len;
            if rest[len..].starts_with("\r\n") {
                self.offset += 2;
            } else if len < rest.len() {
                self.offset += 1;
            }
            if marker(rest, "...") {
                if !started && !directives {
                    // Validate an isolated suffix without decoding a null.
                    Parser::new(&self.input[start..self.offset])?.document(())?;
                    return Ok(None);
                }
                break;
            }
            let content = line.trim_start_matches([' ', '\t']);
            if !started && content.starts_with('%') {
                directives = true;
            } else if quotes.quote.is_some() || (!content.is_empty() && !content.starts_with('#')) {
                quotes.line(if !started && marker(rest, "---") {
                    &line[3..]
                } else {
                    line
                });
                started = true;
            }
        }
        let doc = &self.input[start..self.offset];
        if !started && !directives {
            // Even a comment-only suffix must not hide control characters.
            Parser::new(doc)?;
            return Ok(None);
        }
        from_str(doc).map(Some)
    }
}

impl<'de, T: Deserialize<'de>> Iterator for YamlStream<'de, T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.offset < self.input.len() {
            let start = self.offset;
            match self.read() {
                Ok(Some(doc)) => return Some(Ok(doc)),
                Ok(None) => continue,
                Err(error) => {
                    self.offset = self.input.len();
                    return Some(Err(Error::at(
                        self.input.as_bytes(),
                        start + error.offset,
                        error.message,
                    )));
                }
            }
        }
        None
    }
}

impl<'de, T: Deserialize<'de>> FusedIterator for YamlStream<'de, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_bom_lines_are_scanned_once() {
        // Re-parsing prefixes here would scan several gigabytes per scalar.
        let n = 32_768;
        for (q, line, decoded) in [
            ('"', "l'été \\\"\\\\", "l'été \"\\"),
            ('\'', "l''été \"\\", "l'été \"\\"),
        ] {
            let body = format!("\u{feff}--- {line}\r\n").repeat(n);
            let input = format!("--- {q}début\n{body}fin{q}\n\u{feff}--- suivant\n");
            let mut docs = stream::<String>(&input);
            let expected = format!("\u{feff}--- {decoded} ").repeat(n);
            assert_eq!(
                docs.next().unwrap().unwrap(),
                format!("début {expected}fin")
            );
            assert_eq!(docs.next().unwrap().unwrap(), "suivant");
            assert!(docs.next().is_none());
        }
    }

    #[test]
    fn leading_colon_in_a_plain_scalar_does_not_open_a_quote() {
        let mut docs = stream::<crate::Value>("--- [:'x]\n\u{feff}--- suite\n");
        assert_eq!(docs.next().unwrap().unwrap()[0].as_str(), Some(":'x"));
        assert_eq!(docs.next().unwrap().unwrap().as_str(), Some("suite"));
        assert!(docs.next().is_none());
    }

    #[test]
    fn leading_colon_in_a_plain_scalar_does_not_close_the_next_quote() {
        let mut docs = stream::<Vec<String>>("--- [:','\n\u{feff}--- b']\n");
        assert_eq!(docs.next().unwrap().unwrap(), [":'", " \u{feff}--- b"]);
        assert!(docs.next().is_none());
    }

    #[test]
    fn adjacent_flow_values_can_still_contain_a_marker() {
        for node in [
            "{:'a\n\u{feff}--- b'}",
            "{k: [], :'a\n\u{feff}--- b'}",
            "['k':'a\n\u{feff}--- b']",
            "[[]:'a\n\u{feff}--- b']",
        ] {
            let input = format!("--- {node}\n");
            let mut docs = stream::<crate::Value>(&input);
            docs.next().unwrap().unwrap();
            assert!(docs.next().is_none());
        }
    }

    #[test]
    fn only_scalar_delimiters_change_quote_state() {
        for first in ["l'été", "un \" mot", "avant # '", "|-\n  \""] {
            let input = format!("--- {first}\n\u{feff}--- suite");
            let mut docs = stream::<String>(&input);
            docs.next().unwrap().unwrap();
            assert_eq!(docs.next().unwrap().unwrap(), "suite");
        }
        let input =
            "--- [l'été, \"un\\\n\u{feff}--- deux\", 'a\n\u{feff}--- b']\n\u{feff}--- [fin]";
        let mut docs = stream::<Vec<String>>(input);
        assert_eq!(
            docs.next().unwrap().unwrap(),
            ["l'été", "un\u{feff}--- deux", "a \u{feff}--- b"]
        );
        assert_eq!(docs.next().unwrap().unwrap(), ["fin"]);
    }
}
