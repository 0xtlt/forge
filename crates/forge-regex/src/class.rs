//! Disjoint scalar ranges for compilation, with a bitmap for the ASCII hot path.
use crate::unicode;

pub(crate) type Range = (u32, u32);
const MAX: u32 = char::MAX as u32;

#[derive(Clone, Debug, Default)]
pub(crate) struct Ranges(pub Vec<Range>);

impl Ranges {
    pub fn literal(ch: char) -> Self {
        Self(vec![(ch as u32, ch as u32)])
    }

    pub fn property(name: &str) -> Option<Self> {
        use unicode::*;
        let mut normalized = name.to_ascii_lowercase();
        normalized.retain(|c| !matches!(c, '_' | '-' | ' '));
        let ranges = match normalized.as_str() {
            "decimalnumber" | "digit" => ND,
            "whitespace" | "space" => SPACE,
            "alphabetic" | "alpha" => ALPHABETIC,
            "lowercase" | "lower" => LOWERCASE,
            "uppercase" | "upper" => UPPERCASE,
            "xidstart" | "xids" => XID_START,
            "xidcontinue" | "xidc" => XID_CONTINUE,
            "greek" | "grek" => GREEK,
            "latin" | "latn" => LATIN,
            "cyrillic" | "cyrl" => CYRILLIC,
            "han" | "hani" => HAN,
            "ascii" => &[(0, 127)],
            "any" => &[(0, MAX)],
            other => {
                let key = match other {
                    "letter" => "l",
                    "mark" => "m",
                    "number" => "n",
                    "punctuation" | "punct" => "p",
                    "symbol" => "s",
                    "separator" => "z",
                    "other" => "c",
                    "uppercaseletter" => "lu",
                    "lowercaseletter" => "ll",
                    "control" | "cntrl" => "cc",
                    "unassigned" => "cn",
                    other => other,
                };
                if key.is_empty() {
                    return None;
                }
                let mut set = Self::default();
                for &(tag, ranges) in CATEGORIES {
                    if tag.starts_with(key) || (key == "lc" && matches!(tag, "lu" | "ll" | "lt")) {
                        set.0.extend_from_slice(ranges);
                    }
                }
                if set.0.is_empty() {
                    return None;
                }
                set.normalize();
                return Some(set);
            }
        };
        Some(Self(ranges.to_vec()))
    }

    pub fn ascii(name: &str) -> Option<Self> {
        let ranges: &[Range] = match name {
            "alnum" => &[(48, 57), (65, 90), (97, 122)],
            "alpha" => &[(65, 90), (97, 122)],
            "ascii" => &[(0, 127)],
            "blank" => &[(9, 9), (32, 32)],
            "cntrl" => &[(0, 31), (127, 127)],
            "digit" => &[(48, 57)],
            "graph" => &[(33, 126)],
            "lower" => &[(97, 122)],
            "print" => &[(32, 126)],
            "punct" => &[(33, 47), (58, 64), (91, 96), (123, 126)],
            "space" => &[(9, 13), (32, 32)],
            "upper" => &[(65, 90)],
            "word" => &[(48, 57), (65, 90), (95, 95), (97, 122)],
            "xdigit" => &[(48, 57), (65, 70), (97, 102)],
            _ => return None,
        };
        Some(Self(ranges.to_vec()))
    }

    pub fn shorthand(ch: char, unicode: bool) -> Self {
        let (ascii, full) = match ch.to_ascii_lowercase() {
            'd' => ("digit", unicode::ND),
            'w' => ("word", unicode::WORD),
            _ => ("space", unicode::SPACE),
        };
        let mut set = if unicode {
            Self(full.to_vec())
        } else {
            Self::ascii(ascii).unwrap()
        };
        if ch.is_ascii_uppercase() {
            set.negate();
        }
        set
    }

    pub fn normalize(&mut self) {
        self.0.sort_unstable();
        let mut len = 0;
        for i in 0..self.0.len() {
            let (lo, hi) = self.0[i];
            if len > 0 && lo <= self.0[len - 1].1 + 1 {
                self.0[len - 1].1 = self.0[len - 1].1.max(hi);
            } else {
                self.0[len] = (lo, hi);
                len += 1;
            }
        }
        self.0.truncate(len);
    }

    // Case-close before complementing, so (?i)[^a] rejects both a and A.
    pub fn fold(&mut self, unicode: bool) {
        let pairs = unicode::FOLDS;
        let len = self.0.len();
        for i in 0..len {
            let (lo, hi) = self.0[i];
            let start = pairs.partition_point(|&(_, end, _)| end < lo);
            for &(a, b, delta) in &pairs[start..] {
                if a > hi {
                    break;
                }
                let l = lo.max(a);
                let h = hi.min(b);
                let from = (l as i32 + delta) as u32;
                let to = (h as i32 + delta) as u32;
                if unicode || (h <= 127 && to <= 127) {
                    self.0.push((from, to));
                }
            }
        }
        self.normalize();
    }

    pub fn negate(&mut self) {
        let mut start = 0;
        let mut out = Vec::with_capacity(self.0.len() + 1);
        for &(lo, hi) in &self.0 {
            if start < lo {
                out.push((start, lo - 1));
            }
            start = hi + 1;
        }
        if start <= MAX {
            out.push((start, MAX));
        }
        self.0 = out;
    }

    pub fn intersect(&mut self, other: &Self) {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while let (Some(&(a, b)), Some(&(c, d))) = (self.0.get(i), other.0.get(j)) {
            if a <= d && c <= b {
                out.push((a.max(c), b.min(d)));
            }
            if b <= d {
                i += 1;
            }
            if b >= d {
                j += 1;
            }
        }
        self.0 = out;
    }

    pub fn combine(&mut self, op: char, mut right: Self) {
        match op {
            '&' => self.intersect(&right),
            '-' => {
                right.negate();
                self.intersect(&right);
            }
            _ => {
                let mut both = self.clone();
                both.intersect(&right);
                both.negate();
                self.0.append(&mut right.0);
                self.normalize();
                self.intersect(&both);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Class {
    pub ascii: u128,
    pub ranges: Vec<Range>,
}

impl Class {
    pub fn new(ranges: Ranges) -> Self {
        let mut ascii = 0;
        for &(lo, hi) in &ranges.0 {
            if lo >= 128 {
                break;
            }
            ascii |= (u128::MAX << lo) & (u128::MAX >> (127 - hi.min(127)));
        }
        Self {
            ascii,
            ranges: ranges.0,
        }
    }

    #[inline]
    pub fn contains(&self, ch: char) -> bool {
        if ch.is_ascii() {
            (self.ascii >> ch as u32) & 1 != 0
        } else {
            in_ranges(&self.ranges, ch)
        }
    }

    pub fn width(&self) -> Option<usize> {
        let &(lo, _) = self.ranges.first()?;
        let &(_, hi) = self.ranges.last()?;
        let n = char::from_u32(lo)?.len_utf8();
        (char::from_u32(hi)?.len_utf8() == n).then_some(n)
    }
}

fn in_ranges(ranges: &[Range], ch: char) -> bool {
    let n = ch as u32;
    let i = ranges.partition_point(|&(_, hi)| hi < n);
    ranges.get(i).is_some_and(|&(lo, _)| lo <= n)
}

#[inline]
pub(crate) fn is_word(ch: char) -> bool {
    if ch.is_ascii() {
        ch.is_ascii_alphanumeric() || ch == '_'
    } else {
        in_ranges(unicode::WORD, ch)
    }
}
