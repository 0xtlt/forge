//! Conservative literal extraction. A prefix is consulted only when no
//! earlier start is live. A required byte can rule out the entire search.
use crate::class::Class;
use crate::program::context;
use crate::simd::{memchr, memchr2, memchr3, Prefixes, Substring};
use crate::syntax::{Expr, Kind, Look};
use std::ops::Range;

pub(crate) enum Prefix {
    None,
    Literal(Substring),
    Bytes(Vec<u8>),
}

impl Prefix {
    pub fn next(&self, text: &str, from: usize) -> Option<usize> {
        let offset = match self {
            Self::None => 0,
            Self::Literal(s) => s.find(&text[from..])?,
            Self::Bytes(set) => scan(&text.as_bytes()[from..], set)?,
        };
        Some(from + offset)
    }
}

fn scan(bytes: &[u8], keys: &[u8]) -> Option<usize> {
    match *keys {
        [a] => memchr(bytes, a),
        [a, b] => memchr2(bytes, a, b),
        [a, b, c] => memchr3(bytes, a, b, c),
        _ => None,
    }
}

pub(crate) struct Filter {
    pub prefix: Prefix,
    pub required: Option<u8>,
    pub exact: bool,
    pub words: Option<Words>,
}

impl Filter {
    pub fn new(root: &Expr, classes: &[Class]) -> Self {
        let mut literal = String::new();
        let exact = append(root, &mut literal);
        if literal.is_empty() && !exact {
            if let Kind::Seq(nodes) = &unwrap(root).kind {
                for n in nodes
                    .iter()
                    .skip_while(|n| matches!(n.kind, Kind::Assert(_)))
                {
                    if !append(n, &mut literal) {
                        break;
                    }
                }
            }
        }
        let mut keys = Vec::new();
        let prefix = if exact || !literal.is_empty() {
            Prefix::Literal(Substring::new(literal))
        } else if first(root, classes, &mut keys) == Some(false) && !keys.is_empty() {
            Prefix::Bytes(keys)
        } else {
            Prefix::None
        };
        let required = required(root).filter(|b| match &prefix {
            Prefix::None => true,
            Prefix::Bytes(keys) => !keys.contains(b),
            Prefix::Literal(s) => !s.text.as_bytes().contains(b),
        });
        let words = if exact { None } else { Words::new(root) };
        Self {
            prefix,
            required,
            exact,
            words,
        }
    }
}

// Return true iff the whole expression is a fixed literal. On failure keep
// the exact prefix up to the first assertion, branch or variable repetition.
fn append(expr: &Expr, out: &mut String) -> bool {
    match &expr.kind {
        Kind::Literal(c) => {
            out.push(*c);
            true
        }
        Kind::Capture(_, sub) => append(sub, out),
        Kind::Seq(nodes) => nodes.iter().all(|n| append(n, out)),
        Kind::Repeat { body, min, max, .. } => {
            for _ in 0..*min {
                if !append(body, out) {
                    return false;
                }
            }
            *max == Some(*min)
        }
        _ => false,
    }
}

fn insert(keys: &mut Vec<u8>, b: u8) -> Option<()> {
    if !keys.contains(&b) {
        keys.push(b);
    }
    (keys.len() <= 3).then_some(())
}

// Collect possible first UTF-8 bytes and return nullability. None means a
// wider set than the SIMD scanner can handle, so skip this optimization.
fn first(expr: &Expr, classes: &[Class], keys: &mut Vec<u8>) -> Option<bool> {
    match &expr.kind {
        Kind::Literal(c) => {
            insert(keys, c.encode_utf8(&mut [0; 4]).as_bytes()[0])?;
            Some(false)
        }
        Kind::Class(id) => {
            let class = &classes[*id];
            if class.ranges.last().is_some_and(|&(_, end)| end >= 128) {
                return None;
            }
            let mut mask = class.ascii;
            while mask != 0 {
                insert(keys, mask.trailing_zeros() as u8)?;
                mask &= mask - 1;
            }
            Some(false)
        }
        Kind::Seq(nodes) => {
            for n in nodes {
                if !first(n, classes, keys)? {
                    return Some(false);
                }
            }
            Some(true)
        }
        Kind::Alt(arms) => {
            let mut nullable = false;
            for n in arms {
                nullable |= first(n, classes, keys)?;
            }
            Some(nullable)
        }
        Kind::Capture(_, body) => first(body, classes, keys),
        Kind::Repeat { body, min, .. } => Some(first(body, classes, keys)? || *min == 0),
        Kind::Assert(_) => Some(true),
    }
}

fn required(expr: &Expr) -> Option<u8> {
    match &expr.kind {
        Kind::Literal(c) if c.is_ascii() => Some(*c as u8),
        Kind::Seq(nodes) => nodes
            .iter()
            .filter_map(required)
            .max_by_key(|b| b.is_ascii_punctuation()),
        Kind::Capture(_, body) => required(body),
        Kind::Repeat { body, min, .. } if *min > 0 => required(body),
        _ => None,
    }
}

fn unwrap(mut node: &Expr) -> &Expr {
    while let Kind::Capture(_, child) = &node.kind {
        node = child;
    }
    node
}

/// An ordered list of literal alternatives, optionally surrounded by
/// assertions. Each bit in the dispatch table is one alternative, in order.
pub(crate) struct Words {
    list: Vec<String>,
    prefixes: Option<Prefixes>,
    dispatch: Box<[u16; 256]>,
    keys: Vec<u8>,
    left: Option<Look>,
    right: Option<Look>,
}

impl Words {
    fn new(root: &Expr) -> Option<Self> {
        let mut node = unwrap(root);
        let (mut left, mut right) = (None, None);
        if let Kind::Seq(seq) = &node.kind {
            let mut slice = &seq[..];
            if let [Expr {
                kind: Kind::Assert(look),
                ..
            }, rest @ ..] = slice
            {
                left = Some(*look);
                slice = rest;
            }
            if let [rest @ .., Expr {
                kind: Kind::Assert(look),
                ..
            }] = slice
            {
                right = Some(*look);
                slice = rest;
            }
            let [sub] = slice else { return None };
            node = unwrap(sub);
        }
        let Kind::Alt(arms) = &node.kind else {
            return None;
        };
        if arms.len() > 16 {
            return None;
        }
        let mut dispatch = Box::new([0u16; 256]);
        let mut keys = Vec::new();
        let mut list = Vec::new();
        for (i, arm) in arms.iter().enumerate() {
            let mut s = String::new();
            if !append(arm, &mut s) || s.is_empty() || s.len() > 64 {
                return None;
            }
            let b = s.as_bytes()[0];
            dispatch[b as usize] |= 1 << i;
            if !keys.contains(&b) {
                keys.push(b);
            }
            list.push(s);
        }
        let prefixes = Prefixes::new(&list);
        Some(Self {
            list,
            keys,
            dispatch,
            left,
            right,
            prefixes,
        })
    }

    pub fn find(&self, text: &str, mut at: usize) -> Option<Range<usize>> {
        let bytes = text.as_bytes();
        let valid = |look: Option<Look>, n| {
            look.is_none_or(|look| {
                look.matches(
                    context(text[..n].chars().next_back(), u8::MAX),
                    context(text[n..].chars().next(), u8::MAX),
                )
            })
        };
        while at < bytes.len() {
            if let Some(prefixes) = &self.prefixes {
                at += prefixes.skip(&bytes[at..]);
            }
            if self.keys.len() <= 3 && self.prefixes.is_none() {
                at += scan(&bytes[at..], &self.keys)?;
            }
            let mut bits = self.dispatch[bytes[at] as usize];
            if bits != 0 {
                while bits != 0 {
                    let s = &self.list[bits.trailing_zeros() as usize];
                    let end = at + s.len();
                    if bytes[at..].starts_with(s.as_bytes())
                        && valid(self.left, at)
                        && valid(self.right, end)
                    {
                        return Some(at..end);
                    }
                    bits &= bits - 1;
                }
            }
            at += 1;
        }
        None
    }
}
