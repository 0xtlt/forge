use crate::{Captures, Regex};
use std::borrow::Cow;

/// Replacement text or a closure taking a reference to [Captures].
pub trait Replacer {
    /// Append the replacement for this match.
    fn replace_append(&mut self, caps: &Captures<'_>, dst: &mut String);

    /// Return fixed text when no group expansion or callback is needed.
    fn no_expansion(&mut self) -> Option<&str> {
        None
    }
}

impl<F, T> Replacer for F
where
    F: FnMut(&Captures<'_>) -> T,
    T: AsRef<str>,
{
    fn replace_append(&mut self, caps: &Captures<'_>, dst: &mut String) {
        dst.push_str(self(caps).as_ref());
    }
}

macro_rules! text_replacer {
    ($ty:ty) => {
        impl Replacer for $ty {
            fn replace_append(&mut self, caps: &Captures<'_>, dst: &mut String) {caps.expand(self, dst);}
            fn no_expansion(&mut self) -> Option<&str> {
                if self.contains('$') { None } else {Some(self)}
            }
        }
    };
}

text_replacer!(&str);
text_replacer!(String);
text_replacer!(&String);
text_replacer!(Cow<'_, str>);

/// Literal replacement text. Dollar signs are copied unchanged.
#[derive(Clone, Copy, Debug)]
pub struct NoExpand<'a>(pub &'a str);

impl Replacer for NoExpand<'_> {
    fn replace_append(&mut self, _: &Captures<'_>, dst: &mut String) {
        dst.push_str(self.0);
    }
    fn no_expansion(&mut self) -> Option<&str> {
        Some(self.0)
    }
}

impl Captures<'_> {
    /// Append a template with numbered or named references expanded. Braces
    /// delimit a name or number. `$name` consumes `[A-Za-z0-9_]+` greedily.
    /// Use `${name}` for Unicode or punctuation. `$$` denotes a literal dollar.
    /// Missing and nonparticipating groups expand to the empty string.
    pub fn expand(&self, mut template: &str, dst: &mut String) {
        while let Some(i) = template.find('$') {
            dst.push_str(&template[..i]);
            template = &template[i + 1..];
            if let Some(tail) = template.strip_prefix('$') {
                dst.push('$');
                template = tail;
                continue;
            }
            let key = if let Some(braced) = template.strip_prefix('{') {
                let Some(end) = braced.find('}') else {
                    dst.push('$');
                    continue;
                };
                template = &braced[end + 1..];
                &braced[..end]
            } else {
                let n = template
                    .bytes()
                    .take_while(|&b| b.is_ascii_alphanumeric() || b == b'_')
                    .count();
                if n == 0 {
                    dst.push('$');
                    continue;
                }
                let key = &template[..n];
                template = &template[n..];
                key
            };
            let m = if let Ok(index) = key.parse::<usize>() {
                self.get(index)
            } else {
                self.name(key)
            };
            if let Some(m) = m {
                dst.push_str(m.as_str());
            }
        }
        dst.push_str(template);
    }
}

impl Regex {
    /// Replace the first match, borrowing the original text if no match exists.
    pub fn replace<'h, R: Replacer>(&self, text: &'h str, replacement: R) -> Cow<'h, str> {
        self.replacen(text, 1, replacement)
    }

    /// Replace every non-overlapping match. String replacements support
    /// numbered and named references, for example $1 and $name.
    pub fn replace_all<'h, R: Replacer>(&self, text: &'h str, replacement: R) -> Cow<'h, str> {
        self.replacen(text, 0, replacement)
    }

    /// Replace at most limit matches. A limit of zero replaces all matches.
    pub fn replacen<'h, R: Replacer>(
        &self,
        text: &'h str,
        limit: usize,
        mut replacement: R,
    ) -> Cow<'h, str> {
        let n = if limit == 0 { usize::MAX } else { limit };
        let mut matches = self.find_iter(text).take(n).peekable();
        if matches.peek().is_none() {
            return Cow::Borrowed(text);
        }
        let mut result = String::with_capacity(text.len());
        let mut last = 0;
        for m in matches {
            result.push_str(&text[last..m.start()]);
            if let Some(s) = replacement.no_expansion() {
                result.push_str(s);
            } else {
                replacement.replace_append(&self.groups(m), &mut result);
            }
            last = m.end();
        }
        result.push_str(&text[last..]);
        Cow::Owned(result)
    }
}
