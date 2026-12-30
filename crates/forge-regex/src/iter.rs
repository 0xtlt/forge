use crate::program::{context, Closure, Inst, Step};
use crate::{Captures, Match, Regex, UNSET};
use std::iter::FusedIterator;

impl Regex {
    /// Iterate over non-overlapping matches in leftmost-first order.
    pub fn find_iter<'r, 'h>(&'r self, text: &'h str) -> Matches<'r, 'h> {
        Matches {
            regex: self,
            text,
            next: Some(0),
            last: None,
            reread: 0,
            ends: None,
        }
    }

    /// Iterate over capture groups for all non-overlapping matches.
    pub fn captures_iter<'r, 'h>(&'r self, text: &'h str) -> CaptureMatches<'r, 'h> {
        CaptureMatches(self.find_iter(text))
    }

    /// Iterate over substrings separated by matches, including empty fields.
    pub fn split<'r, 'h>(&'r self, text: &'h str) -> Split<'r, 'h> {
        Split {
            matches: self.find_iter(text),
            last: Some(0),
        }
    }
}

/// Non-overlapping matches from [Regex::find_iter].
pub struct Matches<'r, 'h> {
    regex: &'r Regex,
    text: &'h str,
    next: Option<usize>,
    last: Option<usize>,
    reread: usize,
    ends: Option<Ends>,
}

impl<'h> Iterator for Matches<'_, 'h> {
    type Item = Match<'h>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let from = self.next.take()?;
            let range = if let Some(ends) = &self.ends {
                ends.find(from)?
            } else {
                let (found, read) = self.regex.search(self.text, from, false);
                let found = found?;
                self.reread = self.reread.saturating_add(read.saturating_sub(found.end));
                if self.reread > self.text.len().max(4096) {
                    self.ends = Some(Ends::new(self.regex, self.text, found.end));
                }
                found
            };
            let m = Match::new(self.text, range);
            if m.is_empty() {
                self.next = self.text[m.end..]
                    .chars()
                    .next()
                    .map(|ch| m.end + ch.len_utf8());
                if self.last == Some(m.end) {
                    continue;
                }
            } else {
                self.next = Some(m.end);
            }
            self.last = Some(m.end);
            return Some(m);
        }
    }
}

impl FusedIterator for Matches<'_, '_> {}

/// Non-overlapping capture groups from [Regex::captures_iter].
pub struct CaptureMatches<'r, 'h>(Matches<'r, 'h>);

impl<'h> Iterator for CaptureMatches<'_, 'h> {
    type Item = Captures<'h>;
    fn next(&mut self) -> Option<Self::Item> {
        let m = self.0.next()?;
        Some(self.0.regex.groups(m))
    }
}

impl FusedIterator for CaptureMatches<'_, '_> {}

/// Substrings returned by [Regex::split].
pub struct Split<'r, 'h> {
    matches: Matches<'r, 'h>,
    last: Option<usize>,
}

impl<'h> Iterator for Split<'_, 'h> {
    type Item = &'h str;
    fn next(&mut self) -> Option<Self::Item> {
        let start = self.last.take()?;
        let end = if let Some(m) = self.matches.next() {
            self.last = Some(m.end);
            m.start
        } else {
            self.matches.text.len()
        };
        Some(&self.matches.text[start..end])
    }
}

impl FusedIterator for Split<'_, '_> {}

// A losing long alternative (e.g. ".*z|a" on only a's) can otherwise make
// successive unanchored searches quadratic. Once rescans exceed a full pass,
// tabulate the best end for every remaining start in one right-to-left pass.
// At each boundary we need only the start PC and the targets of consuming
// instructions. The ordered closure resolves nullable cycles independently
// for each seed. This uses O(n + m) extra space and O(n) time for fixed m.
struct Ends {
    base: usize,
    ends: Vec<usize>,
}

impl Ends {
    fn new(re: &Regex, text: &str, base: usize) -> Self {
        let c = &re.compiled;
        let p = &c.forward;
        let mut seeds = vec![p.start];
        for inst in &p.code {
            if let Inst::Consume(_, next) = *inst {
                seeds.push(next);
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        let mut closure = Closure::new(p.code.len());
        let mut now = vec![UNSET; p.code.len()];
        let mut after = now.clone();
        let mut ends = vec![UNSET; text.len() - base + 1];
        let mut pos = text.len();
        loop {
            let ch = text[pos..].chars().next();
            let prev = text[..pos].chars().next_back();
            let step = Step {
                program: p,
                classes: &c.classes,
                ch,
                pos,
                left: context(prev, p.mask),
                right: context(ch, p.mask),
            };
            for &pc in &seeds {
                closure.begin();
                let mut end = UNSET;
                let accept = closure.visit(pc, &step, &mut [], |next, _| {
                    if end == UNSET {
                        end = after[next];
                    }
                });
                now[pc] = if end == UNSET && accept { pos } else { end };
            }
            ends[pos - base] = now[p.start];
            if pos == base {
                break;
            }
            std::mem::swap(&mut now, &mut after);
            pos -= prev.unwrap().len_utf8();
        }
        Self { base, ends }
    }

    fn find(&self, from: usize) -> Option<std::ops::Range<usize>> {
        let i = from - self.base;
        let skip = self.ends[i..].iter().position(|&n| n != UNSET)?;
        Some(from + skip..self.ends[i + skip])
    }
}
