//! Regular expressions on UTF-8 strings with bounded, non-backtracking search.
//!
//! The first alternative at the earliest start wins. Offsets are byte offsets
//! at UTF-8 character boundaries. Compile once and reuse the expression.
//!
//! ```
//! use forge_regex::Regex;
//!
//! let re = Regex::new(r"(?<key>\w+)=(\d+)")?;
//! let text = "port=443 retries=3";
//! let caps = re.captures(text).unwrap();
//! assert_eq!(&caps["key"], "port");
//! assert_eq!(caps.get(2).unwrap().range(), 5..8);
//! assert_eq!(re.replace_all(text, "$key:$2"), "port:443 retries:3");
//! # Ok::<(), forge_regex::Error>(())
//! ```
//!
//! For fixed pattern size, search is linear in the input. The ordered
//! Thompson VM handles capture groups, Unicode boundaries and cache pressure.
//! Backreferences and lookaround are rejected during compilation.
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod class;
mod dfa;
mod iter;
mod linear;
mod literal;
mod pike;
mod program;
mod replace;
mod set;
mod simd;
mod syntax;
mod unicode;

pub use iter::{CaptureMatches, Matches, Split};
pub use replace::{NoExpand, Replacer};
pub use set::{RegexSet, SetMatches};

use class::Class;
use dfa::{Alphabet, Cache, Search};
use linear::{Linear, Outcome};
use literal::{Filter, Prefix};
use pike::{Mode, Pike, Vm};
use program::{Closure, Inst, Program};
use std::fmt;
use std::ops::{Index, Range};
use std::sync::{Arc, Mutex, MutexGuard};

/// A syntax error or a compilation limit exceeded by a pattern.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Error {
    offset: usize,
    message: &'static str,
}

impl Error {
    fn new(offset: usize, message: &'static str) -> Self {
        Self { offset, message }
    }

    /// Byte offset in the pattern where parsing stopped.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Reason for rejecting the pattern.
    pub fn message(&self) -> &str {
        self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "regex error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for Error {}

/// Quote all regular expression metacharacters in a literal string.
pub fn escape(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for c in text.chars() {
        if r"\.+*?()|[]{}^$#&-~".contains(c) {
            result.push('\\');
        }
        result.push(c);
    }
    result
}

/// A borrowed match, including its half-open byte range in the original text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Match<'h> {
    text: &'h str,
    start: usize,
    end: usize,
}

impl<'h> Match<'h> {
    fn new(text: &'h str, range: Range<usize>) -> Self {
        Self {
            text,
            start: range.start,
            end: range.end,
        }
    }
    /// First byte of this match.
    pub fn start(&self) -> usize {
        self.start
    }
    /// First byte after this match.
    pub fn end(&self) -> usize {
        self.end
    }
    /// Half-open byte range of the match.
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
    /// Matched substring.
    pub fn as_str(&self) -> &'h str {
        &self.text[self.range()]
    }
    /// Number of bytes in the match.
    pub fn len(&self) -> usize {
        self.end - self.start
    }
    /// Whether this is a zero-width match.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

type Names = Arc<[Option<String>]>;
const UNSET: usize = usize::MAX;

/// Participating capture groups, indexed in opening-parenthesis order.
/// Group zero is the whole match. Indexing panics for missing groups. Use
/// [get](Self::get) or [name](Self::name) for optional groups.
#[derive(Clone, Debug)]
pub struct Captures<'h> {
    text: &'h str,
    slots: Vec<usize>,
    names: Names,
}

impl<'h> Captures<'h> {
    /// Return a group by number, or None if absent or unmatched.
    pub fn get(&self, index: usize) -> Option<Match<'h>> {
        if index >= self.len() {
            return None;
        }
        let start = self.slots[2 * index];
        let end = self.slots[2 * index + 1];
        (start != UNSET && end != UNSET).then(|| Match::new(self.text, start..end))
    }

    /// Return a named group if it participated in this match.
    pub fn name(&self, name: &str) -> Option<Match<'h>> {
        self.get(self.names.iter().position(|s| s.as_deref() == Some(name))?)
    }

    /// Total number of capture slots, including group zero.
    pub fn len(&self) -> usize {
        self.names.len()
    }
    /// Always false because group zero is present.
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Iterate over all groups, yielding None for nonparticipating groups.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<Match<'h>>> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }
}

impl Index<usize> for Captures<'_> {
    type Output = str;
    fn index(&self, i: usize) -> &str {
        self.get(i).expect("missing capture group").as_str()
    }
}
impl Index<&str> for Captures<'_> {
    type Output = str;
    fn index(&self, name: &str) -> &str {
        self.name(name).expect("missing named capture").as_str()
    }
}

struct Compiled {
    pattern: String,
    names: Names,
    classes: Vec<Class>,
    forward: Program,
    reverse: Program,
    alphabet: Alphabet,
    filter: Filter,
    linear: Option<Linear>,
    width: Option<usize>,
}

struct Scratch {
    closure: Closure,
    pike: Pike,
    forward: Cache,
    reverse: Cache,
}

impl Scratch {
    fn new(c: &Compiled) -> Self {
        let n = c.forward.code.len();
        Self {
            closure: Closure::new(n),
            pike: Pike::new(n),
            forward: Cache::new(&c.forward, &c.alphabet),
            reverse: Cache::new(&c.reverse, &c.alphabet),
        }
    }
}

/// A compiled, reusable regular expression. Sharing across threads is safe.
/// Clones share the immutable program and have independent search caches.
pub struct Regex {
    compiled: Arc<Compiled>,
    scratch: Mutex<Scratch>,
}

impl Clone for Regex {
    fn clone(&self) -> Self {
        Self::from_compiled(self.compiled.clone())
    }
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Regex").field(&self.as_str()).finish()
    }
}

impl fmt::Display for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Regex {
    type Err = Error;
    fn from_str(pattern: &str) -> Result<Self, Error> {
        Self::new(pattern)
    }
}

impl Regex {
    /// Compile a pattern. Invalid syntax, unsupported constructs and excessive
    /// program size return an [Error] with a byte offset.
    pub fn new(pattern: &str) -> Result<Self, Error> {
        let syntax::Parsed {
            root,
            mut names,
            classes,
        } = syntax::parse(pattern)?;
        let filter = Filter::new(&root, &classes);
        let linear = if filter.exact || filter.words.is_some() {
            None
        } else {
            Linear::new(&root, &classes, &filter.prefix)
        };
        let forward = Program::compile(&root, false);
        // A {0} quantifier erases its groups. Preserve the numeric slots
        // before any later group, but expose only names present in the code.
        let mut used = vec![false; names.len()];
        used[0] = true;
        for inst in &forward.code {
            if let Inst::Save(slot, _) = inst {
                used[*slot / 2] = true;
            }
        }
        names.truncate(used.iter().rposition(|&b| b).unwrap() + 1);
        for (name, live) in names.iter_mut().zip(used) {
            if !live {
                *name = None;
            }
        }
        let reverse = Program::compile(&root, true);
        let alphabet = Alphabet::new(&forward, &classes);
        Ok(Self::from_compiled(Arc::new(Compiled {
            pattern: pattern.to_owned(),
            names: names.into(),
            classes,
            forward,
            reverse,
            alphabet,
            filter,
            linear,
            width: root.width,
        })))
    }

    fn from_compiled(compiled: Arc<Compiled>) -> Self {
        let scratch = Mutex::new(Scratch::new(&compiled));
        // Apple targets allocate the pthread mutex on first lock. Pay
        // that cost with the other scratch storage, before any search.
        #[cfg(target_vendor = "apple")]
        drop(scratch.lock().unwrap());
        Self { scratch, compiled }
    }

    fn scratch(&self) -> MutexGuard<'_, Scratch> {
        self.scratch.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The original pattern, without any rewriting.
    pub fn as_str(&self) -> &str {
        &self.compiled.pattern
    }

    /// Number of capture groups including the whole match.
    pub fn captures_len(&self) -> usize {
        self.compiled.names.len()
    }

    /// Group names in numeric order. Group zero and unnamed groups yield None.
    pub fn capture_names(&self) -> impl ExactSizeIterator<Item = Option<&str>> {
        self.compiled.names.iter().map(|n| n.as_deref())
    }

    /// Return whether a match exists. Stops at the first possible acceptance.
    pub fn is_match(&self, text: &str) -> bool {
        self.search(text, 0, true).0.is_some()
    }

    /// Find the leftmost first match. This operation does not allocate.
    pub fn find<'h>(&self, text: &'h str) -> Option<Match<'h>> {
        self.search(text, 0, false).0.map(|r| Match::new(text, r))
    }

    /// Find the first match with all its capture groups.
    pub fn captures<'h>(&self, text: &'h str) -> Option<Captures<'h>> {
        Some(self.groups(self.find(text)?))
    }

    // The second result records how far the forward scan went. Iterators use
    // this to bound rescans of a long losing alternative.
    fn search(&self, text: &str, from: usize, earliest: bool) -> (Option<Range<usize>>, usize) {
        let c = &self.compiled;
        let filter = &c.filter;
        if filter.exact {
            if let Prefix::Literal(lit) = &filter.prefix {
                let found = filter
                    .prefix
                    .next(text, from)
                    .map(|pos| pos..pos + lit.text.len());
                let read = found.as_ref().map_or(text.len(), |r| r.end);
                return (found, read);
            }
        }
        if let Some(words) = &filter.words {
            let found = words.find(text, from);
            let read = found.as_ref().map_or(text.len(), |r| r.end);
            return (found, read);
        }
        let (from, prior) = if let Some(linear) = &c.linear {
            match linear.find(&c.classes, &filter.prefix, text, from) {
                Outcome::Done(found, read) => return (found, read),
                Outcome::Resume(candidate, read) => (candidate, read),
            }
        } else {
            (from, from)
        };
        if filter
            .required
            .is_some_and(|b| simd::memchr(&text.as_bytes()[from..], b).is_none())
        {
            return (None, text.len());
        }
        let mut scratch = self.scratch();
        let Scratch {
            forward,
            reverse,
            closure,
            pike,
        } = &mut *scratch;
        let query = Search {
            program: &c.forward,
            classes: &c.classes,
            alphabet: &c.alphabet,
            closure,
        };
        if let Ok((end, read)) = forward.forward(query, &filter.prefix, text, from, earliest) {
            let read = read.max(prior);
            let Some(end) = end else { return (None, read) };
            if earliest {
                return (Some(from..end), read);
            }
            if let Some(width) = c.width {
                return (Some(end - width..end), read);
            }
            let query = Search {
                program: &c.reverse,
                classes: &c.classes,
                alphabet: &c.alphabet,
                closure,
            };
            if let Ok(start) = reverse.reverse(query, text, from, end) {
                return (Some(start..end), read);
            }
        }
        let vm = Vm {
            program: &c.forward,
            classes: &c.classes,
            prefix: &filter.prefix,
            closure,
        };
        let (found, read) = pike.run(vm, text, from, Mode::Find { earliest });
        (found, read.max(prior))
    }

    fn groups<'h>(&self, m: Match<'h>) -> Captures<'h> {
        let c = &self.compiled;
        let mut slots = vec![UNSET; 2 * self.captures_len()];
        slots[0] = m.start;
        slots[1] = m.end;
        if self.captures_len() > 1
            && !c
                .linear
                .as_ref()
                .is_some_and(|linear| linear.captures(&c.classes, m.text, m.range(), &mut slots))
        {
            slots[2..].fill(UNSET);
            let mut scratch = self.scratch();
            let Scratch { closure, pike, .. } = &mut *scratch;
            let vm = Vm {
                program: &c.forward,
                classes: &c.classes,
                prefix: &c.filter.prefix,
                closure,
            };
            let (found, _) = pike.run(
                vm,
                m.text,
                m.start,
                Mode::Capture {
                    end: m.end,
                    slots: &mut slots,
                },
            );
            debug_assert_eq!(found, Some(m.range()));
        }
        Captures {
            text: m.text,
            slots,
            names: c.names.clone(),
        }
    }
}
