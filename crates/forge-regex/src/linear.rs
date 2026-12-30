//! Single-path shortcut for sequences of literals and greedy class runs.
//!
//! Only the highest-priority path is tried. If shortening any run could
//! change a failure, hand the entire candidate to the ordered automaton.
//! Never walk a chain of alternative repetition lengths.
use crate::class::Class;
use crate::literal::Prefix;
use crate::program::{context, Test};
use crate::simd::memchr;
use crate::syntax::{Boundary, Expr, Kind, Look};
use crate::unicode;
use std::ops::Range;

enum Op {
    Run {
        test: Test,
        min: usize,
        max: usize,
        choice: bool,
        stop: Option<u8>,
        excluded: Option<u8>,
    },
    Text(String),
    Alternatives(Vec<String>),
    Save(usize),
    Assert(Look),
}

pub(crate) struct Linear {
    ops: Vec<Op>,
    seed: Seed,
}

enum Seed {
    Start,
    Line,
    First(Test),
    Prefix,
    // A mandatory separator immediately after the initial class run.
    Separator {
        byte: u8,
        test: Test,
        min: usize,
        max: usize,
    },
}

pub(crate) enum Outcome {
    Done(Option<Range<usize>>, usize),
    Resume(usize, usize),
}

struct Attempt {
    pos: usize,
    choice: bool,
    read: usize,
    matched: bool,
}

impl Linear {
    pub fn new(root: &Expr, classes: &[Class], prefix: &Prefix) -> Option<Self> {
        let mut ops = Vec::new();
        lower(root, &mut ops)?;
        let mut next = None;
        let mut assertions = false;
        for op in ops.iter_mut().rev() {
            match op {
                Op::Text(s) => {
                    next = Some((Test::Literal(s.chars().next()?), true));
                    assertions = false;
                }
                Op::Alternatives(_) => {
                    next = None;
                    assertions = true;
                }
                Op::Run {
                    test,
                    min,
                    max,
                    choice,
                    stop,
                    excluded,
                } => {
                    // A scan for a single excluded ASCII byte also handles
                    // arbitrary UTF-8 between delimiters, with no decoding.
                    if let Test::Class(id) = *test {
                        if *max == usize::MAX && *min <= 1 {
                            if let &[(0, lo), (hi, 0x10ffff)] = classes[id].ranges.as_slice() {
                                if hi == lo + 2 && hi <= 128 {
                                    *excluded = Some((lo + 1) as u8);
                                }
                            }
                        }
                    }
                    *choice = min != max
                        && match next {
                            Some((other, mandatory)) => {
                                !mandatory || !disjoint(*test, other, classes)
                            }
                            None => assertions,
                        };
                    if let Some((Test::Literal(c), true)) = next {
                        if *choice && c.is_ascii() {
                            *stop = Some(c as u8);
                        }
                    }
                    next = Some((*test, *min > 0));
                    assertions = false;
                }
                Op::Assert(_) => assertions = true,
                Op::Save(_) => {}
            }
        }
        let mut significant = ops.iter().filter(|op| !matches!(op, Op::Save(_)));
        let mut first = significant.next()?;
        let mut boundary = false;
        let seed = match first {
            Op::Assert(Look::Start) => Seed::Start,
            Op::Assert(Look::LineStart(false)) => Seed::Line,
            _ => {
                if matches!(first, Op::Assert(Look::Word(Boundary::Both, true))) {
                    boundary = true;
                    first = significant.next()?;
                }
                match first {
                    Op::Run { test, min, max, .. } if *min > 0 => {
                        let (test, min, max) = (*test, *min, *max);
                        let mut seed = Seed::First(test);
                        if let Some(Op::Text(s)) = significant.next() {
                            let byte = s.as_bytes()[0];
                            if byte.is_ascii()
                                && !test.accepts(byte as char, classes)
                                && (!boundary || word_only(test, classes))
                            {
                                seed = Seed::Separator {
                                    byte,
                                    test,
                                    min,
                                    max,
                                };
                            }
                        }
                        seed
                    }
                    Op::Text(_) if !matches!(prefix, Prefix::None) => Seed::Prefix,
                    _ => return None,
                }
            }
        };
        Some(Self { ops, seed })
    }

    pub fn find(&self, classes: &[Class], prefix: &Prefix, text: &str, from: usize) -> Outcome {
        let mut scan = from;
        let mut work = 0usize;
        let mut read = from;
        while scan <= text.len() {
            let mut verified_end = 0;
            let at = match self.seed {
                Seed::Start => {
                    if scan != 0 {
                        break;
                    }
                    0
                }
                Seed::Line => {
                    if scan == 0 || text.as_bytes()[scan - 1] == b'\n' {
                        scan
                    } else if let Some(i) = memchr(&text.as_bytes()[scan..], b'\n') {
                        scan + i + 1
                    } else {
                        break;
                    }
                }
                Seed::First(test) => {
                    while scan < text.len() {
                        let (ch, n) = next_char(text, scan);
                        if test.accepts(ch, classes) {
                            break;
                        }
                        scan += n;
                    }
                    if scan == text.len() {
                        break;
                    }
                    scan
                }
                Seed::Separator {
                    byte,
                    test,
                    min,
                    max,
                } => {
                    let Some(offset) = memchr(&text.as_bytes()[scan..], byte) else {
                        break;
                    };
                    let mut at = scan + offset;
                    let mut count = 0;
                    while at > scan && count < max {
                        let b = text.as_bytes()[at - 1];
                        let c = if b.is_ascii() {
                            b as char
                        } else {
                            text[..at].chars().next_back().unwrap()
                        };
                        if !test.accepts(c, classes) {
                            break;
                        }
                        at -= c.len_utf8();
                        count += 1;
                    }
                    // No start before this separator can reach the next one.
                    scan += offset + 1;
                    if count < min {
                        continue;
                    }
                    // We already checked this entire run, including its
                    // bounds. Its separator is disjoint from the class.
                    verified_end = scan - 1;
                    at
                }
                Seed::Prefix => {
                    let Some(at) = prefix.next(text, scan) else {
                        break;
                    };
                    at
                }
            };
            let result = self.at(classes, text, at, text.len(), verified_end, &mut []);
            read = read.max(result.read);
            if result.matched {
                return Outcome::Done(Some(at..result.pos), read);
            }
            work = work.saturating_add(result.read - at);
            // Bound failed probes as well as successful ones, even on a
            // highly overlapping prefix followed by an unbounded run.
            if result.choice || work > (at - from).saturating_mul(4).saturating_add(128) {
                return Outcome::Resume(at, read);
            }
            if at == text.len() {
                break;
            }
            if !matches!(self.seed, Seed::Separator { .. }) {
                scan = at + next_char(text, at).1;
            }
        }
        Outcome::Done(None, text.len())
    }

    pub fn captures(
        &self,
        classes: &[Class],
        text: &str,
        range: Range<usize>,
        slots: &mut [usize],
    ) -> bool {
        let result = self.at(classes, text, range.start, range.end, 0, slots);
        result.matched && result.pos == range.end
    }

    #[inline]
    fn at(
        &self,
        classes: &[Class],
        text: &str,
        start: usize,
        limit: usize,
        verified_end: usize,
        slots: &mut [usize],
    ) -> Attempt {
        let mut pos = start;
        let mut read = start;
        let mut choice = false;
        for op in &self.ops {
            let ok = match *op {
                Op::Text(ref s) => {
                    if text.as_bytes()[pos..limit].starts_with(s.as_bytes()) {
                        pos += s.len();
                        true
                    } else {
                        false
                    }
                }
                Op::Alternatives(ref arms) => {
                    let rest = &text.as_bytes()[pos..limit];
                    if let Some(s) = arms.iter().find(|s| {
                        rest.first() == s.as_bytes().first() && rest.starts_with(s.as_bytes())
                    }) {
                        pos += s.len();
                        true
                    } else {
                        false
                    }
                }
                Op::Run {
                    test,
                    min,
                    max,
                    choice: ambiguous,
                    stop,
                    excluded,
                } => {
                    if pos < verified_end {
                        pos = verified_end;
                        continue;
                    }
                    let begin = pos;
                    let mut count = 0;
                    if let Some(b) = excluded {
                        count = memchr(&text.as_bytes()[pos..limit], b).unwrap_or(limit - pos);
                        pos += count;
                    } else {
                        while count < max && pos < limit {
                            let (ch, n) = next_char(text, pos);
                            if !test.accepts(ch, classes) {
                                break;
                            }
                            pos += n;
                            count += 1;
                        }
                    }
                    choice |= ambiguous && count > min;
                    // If the next mandatory literal also belongs to this
                    // class, only its last occurrence can end the highest
                    // priority run. A failed suffix still goes to the DFA.
                    if let Some(byte) = stop {
                        if count > min && text.as_bytes().get(pos) != Some(&byte) {
                            if let Some(n) =
                                text.as_bytes()[begin..pos].iter().rposition(|&b| b == byte)
                            {
                                let cut = begin + n;
                                if text[begin..cut].chars().take(min).count() == min {
                                    read = read.max(pos);
                                    pos = cut;
                                }
                            }
                        }
                    }
                    count >= min
                }
                Op::Assert(look) => look.matches(
                    context(text[..pos].chars().next_back(), u8::MAX),
                    context(text[pos..].chars().next(), u8::MAX),
                ),
                Op::Save(slot) => {
                    if !slots.is_empty() {
                        slots[slot] = pos;
                    }
                    true
                }
            };
            if !ok {
                return Attempt {
                    pos,
                    choice,
                    read: read.max(pos),
                    matched: false,
                };
            }
        }
        Attempt {
            pos,
            choice,
            read: read.max(pos),
            matched: true,
        }
    }
}

#[inline]
fn next_char(text: &str, pos: usize) -> (char, usize) {
    let b = text.as_bytes()[pos];
    if b.is_ascii() {
        return (b as char, 1);
    }
    let c = text[pos..].chars().next().unwrap();
    (c, c.len_utf8())
}

fn disjoint(left: Test, right: Test, classes: &[Class]) -> bool {
    match (left, right) {
        (Test::Literal(c), other) | (other, Test::Literal(c)) => !other.accepts(c, classes),
        (Test::Class(a), Test::Class(b)) => {
            let right = &classes[b].ranges;
            classes[a].ranges.iter().all(|&(lo, hi)| {
                let i = right.partition_point(|&(_, end)| end < lo);
                right.get(i).is_none_or(|&(start, _)| start > hi)
            })
        }
    }
}

fn word_only(test: Test, classes: &[Class]) -> bool {
    match test {
        Test::Literal(c) => crate::class::is_word(c),
        Test::Class(id) => classes[id].ranges.iter().all(|&(lo, hi)| {
            let i = unicode::WORD.partition_point(|&(_, end)| end < lo);
            unicode::WORD
                .get(i)
                .is_some_and(|&(a, b)| a <= lo && hi <= b)
        }),
    }
}

fn lower(node: &Expr, ops: &mut Vec<Op>) -> Option<()> {
    if ops.len() >= 128 {
        return None;
    }
    match &node.kind {
        Kind::Literal(c) => {
            if let Some(Op::Text(s)) = ops.last_mut() {
                s.push(*c);
            } else {
                ops.push(Op::Text(c.to_string()));
            }
        }
        Kind::Class(id) => ops.push(Op::Run {
            test: Test::Class(*id),
            min: 1,
            max: 1,
            choice: false,
            stop: None,
            excluded: None,
        }),
        Kind::Assert(look) => ops.push(Op::Assert(*look)),
        Kind::Capture(id, sub) => {
            ops.push(Op::Save(2 * id));
            lower(sub, ops)?;
            ops.push(Op::Save(2 * id + 1));
        }
        Kind::Alt(arms) if arms.len() <= 16 => {
            let mut list = Vec::<String>::new();
            for arm in arms {
                let mut s = String::new();
                match &arm.kind {
                    Kind::Literal(c) => s.push(*c),
                    Kind::Seq(nodes) => {
                        for n in nodes {
                            let Kind::Literal(c) = n.kind else {
                                return None;
                            };
                            s.push(c);
                        }
                    }
                    _ => return None,
                }
                // Prefix-free arms have at most one possible successor.
                if s.is_empty() || list.iter().any(|a| a.starts_with(&s) || s.starts_with(a)) {
                    return None;
                }
                list.push(s);
            }
            ops.push(Op::Alternatives(list));
        }
        Kind::Seq(nodes) => {
            for n in nodes {
                lower(n, ops)?;
            }
        }
        Kind::Repeat {
            body,
            min,
            max,
            greedy,
        } if *greedy || *max == Some(*min) => {
            let test = match body.kind {
                Kind::Literal(c) => Test::Literal(c),
                Kind::Class(id) => Test::Class(id),
                _ if *max == Some(*min) => {
                    for _ in 0..*min {
                        lower(body, ops)?;
                    }
                    return Some(());
                }
                _ => return None,
            };
            ops.push(Op::Run {
                test,
                min: *min,
                max: max.unwrap_or(usize::MAX),
                choice: false,
                stop: None,
                excluded: None,
            });
        }
        _ => return None,
    }
    Some(())
}
