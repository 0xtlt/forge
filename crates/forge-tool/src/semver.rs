//! Semantic versions and Cargo version requirements, for `forge audit`
//! (RustSec `patched`/`unaffected` ranges) and `forge outdated`.
//!
//! Requirements follow Cargo: a bare version is a caret requirement,
//! comparators are separated by commas (all must hold), and `||` separates
//! alternatives (any may hold, as RustSec ranges sometimes write them).

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ident {
    Num(u64),
    Alpha(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<Ident>,
}

fn parse_pre(s: &str) -> Option<Vec<Ident>> {
    s.split('.')
        .map(|p| {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                None
            } else if p.bytes().all(|b| b.is_ascii_digit()) {
                p.parse().ok().map(Ident::Num)
            } else {
                Some(Ident::Alpha(p.to_string()))
            }
        })
        .collect()
}

fn num(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

impl Version {
    pub fn new(major: u64, minor: u64, patch: u64) -> Version {
        Version { major, minor, patch, pre: Vec::new() }
    }

    /// `1.2.3`, `1.2.3-rc.1`, `1.2.3+build` (build metadata is dropped).
    pub fn parse(s: &str) -> Option<Version> {
        let s = s.trim();
        let s = s.split_once('+').map_or(s, |(v, _)| v);
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => (c, parse_pre(p)?),
            None => (s, Vec::new()),
        };
        let mut it = core.split('.');
        let v = Version { major: num(it.next()?)?, minor: num(it.next()?)?, patch: num(it.next()?)?, pre };
        it.next().is_none().then_some(v)
    }

    pub fn is_pre(&self) -> bool {
        !self.pre.is_empty()
    }
}

impl Ord for Ident {
    fn cmp(&self, other: &Ident) -> Ordering {
        match (self, other) {
            (Ident::Num(a), Ident::Num(b)) => a.cmp(b),
            (Ident::Num(_), Ident::Alpha(_)) => Ordering::Less,
            (Ident::Alpha(_), Ident::Num(_)) => Ordering::Greater,
            (Ident::Alpha(a), Ident::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for Ident {
    fn partial_cmp(&self, other: &Ident) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Version) -> Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch)).then_with(|| {
            match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                // A pre-release sorts before its release.
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            }
        })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Version) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        for (i, p) in self.pre.iter().enumerate() {
            f.write_str(if i == 0 { "-" } else { "." })?;
            match p {
                Ident::Num(n) => write!(f, "{n}")?,
                Ident::Alpha(s) => f.write_str(s)?,
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Exact,
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Tilde,
    Caret,
    Wildcard,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Comparator {
    op: Op,
    major: u64,
    minor: Option<u64>,
    patch: Option<u64>,
    pre: Vec<Ident>,
}

/// A version requirement: alternatives (`||`) of comparator sets (`,`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionReq {
    alternatives: Vec<Vec<Comparator>>,
    text: String,
}

fn parse_comparator(s: &str) -> Option<Option<Comparator>> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (op, rest) = [(">=", Op::GreaterEq), ("<=", Op::LessEq), (">", Op::Greater), ("<", Op::Less), ("=", Op::Exact), ("~", Op::Tilde), ("^", Op::Caret)]
        .iter()
        .find_map(|(p, op)| s.strip_prefix(p).map(|r| (Some(*op), r)))
        .unwrap_or((None, s));
    let rest = rest.trim();
    // `*` alone matches everything (bar pre-releases).
    if matches!(rest, "*" | "x" | "X") {
        return (op.is_none()).then_some(None);
    }
    let rest = rest.split_once('+').map_or(rest, |(v, _)| v);
    let (core, pre) = match rest.split_once('-') {
        Some((c, p)) => (c, parse_pre(p)?),
        None => (rest, Vec::new()),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() > 3 {
        return None;
    }
    let wild = |p: &str| matches!(p, "*" | "x" | "X");
    let major = num(parts[0])?;
    let mut minor = None;
    let mut patch = None;
    let mut wildcard = false;
    if let Some(p) = parts.get(1) {
        if wild(p) {
            wildcard = true;
        } else {
            minor = Some(num(p)?);
        }
    }
    if let Some(p) = parts.get(2) {
        if wild(p) {
            wildcard = true;
        } else if wildcard {
            return None;
        } else {
            patch = Some(num(p)?);
        }
    }
    if !pre.is_empty() && patch.is_none() {
        return None;
    }
    let op = match (op, wildcard) {
        (None, true) | (Some(Op::Exact), true) => Op::Wildcard,
        (Some(_), true) => return None,
        (None, false) => Op::Caret,
        (Some(op), false) => op,
    };
    Some(Some(Comparator { op, major, minor, patch, pre }))
}

impl Comparator {
    fn lower(&self) -> Version {
        Version { major: self.major, minor: self.minor.unwrap_or(0), patch: self.patch.unwrap_or(0), pre: self.pre.clone() }
    }

    /// Whether `v` lies in the range (pre-release rules aside).
    fn contains(&self, v: &Version) -> bool {
        let (major, minor, patch) = (self.major, self.minor, self.patch);
        let lo = self.lower();
        // The first version past `major.minor` / `major`.
        let next_minor = |m: u64| Version::new(major, m + 1, 0);
        let next_major = || Version::new(major + 1, 0, 0);
        let below = |hi: Version| *v < hi && !(v.is_pre() && (v.major, v.minor, v.patch) == (hi.major, hi.minor, hi.patch) && hi.pre.is_empty());
        match self.op {
            Op::Exact | Op::Wildcard => match (minor, patch) {
                (Some(_), Some(_)) => *v == lo,
                (Some(m), None) => *v >= lo && below(next_minor(m)),
                (None, _) => *v >= lo && below(next_major()),
            },
            Op::Greater => match (minor, patch) {
                (Some(_), Some(_)) => *v > lo,
                (Some(m), None) => *v >= next_minor(m),
                (None, _) => *v >= next_major(),
            },
            Op::GreaterEq => *v >= lo,
            Op::Less => *v < lo,
            Op::LessEq => match (minor, patch) {
                (Some(_), Some(_)) => *v <= lo,
                (Some(m), None) => below(next_minor(m)),
                (None, _) => below(next_major()),
            },
            Op::Tilde => match minor {
                Some(m) => *v >= lo && below(next_minor(m)),
                None => *v >= lo && below(next_major()),
            },
            Op::Caret => {
                let hi = match (major, minor, patch) {
                    (0, Some(0), Some(p)) => Version::new(0, 0, p + 1),
                    (0, Some(m), _) => Version::new(0, m + 1, 0),
                    _ => next_major(),
                };
                *v >= lo && below(hi)
            }
        }
    }
}

impl VersionReq {
    /// Parses `>= 1.2.3, < 2`, `^0.4`, `~1.2`, `1.*`, `= 1.0.0 || >= 2.1`.
    pub fn parse(s: &str) -> Option<VersionReq> {
        let mut alternatives = Vec::new();
        for alt in s.split("||") {
            let mut set = Vec::new();
            for part in alt.split(',') {
                // `>= 1.2` is also written `>=1.2`; a stray space inside the
                // operator is not valid, but whitespace after it is.
                if let Some(c) = parse_comparator(part)? {
                    set.push(c);
                }
            }
            alternatives.push(set);
        }
        Some(VersionReq { alternatives, text: s.trim().to_string() })
    }

    /// Cargo's semantics: a pre-release only matches a comparator set that
    /// names a pre-release of the same `major.minor.patch`.
    pub fn matches(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| {
            set.iter().all(|c| c.contains(v))
                && (!v.is_pre() || set.iter().any(|c| !c.pre.is_empty() && (c.major, c.minor, c.patch) == (v.major, Some(v.minor), Some(v.patch))))
        })
    }

    /// Pure range membership, pre-releases included (RustSec ranges: a
    /// pre-release of a vulnerable line is vulnerable too).
    pub fn contains(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| set.iter().all(|c| c.contains(v)))
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    fn m(req: &str, ver: &str) -> bool {
        VersionReq::parse(req).unwrap_or_else(|| panic!("bad req {req}")).matches(&v(ver))
    }

    #[test]
    fn parses_and_orders_versions() {
        assert_eq!(v("1.2.3"), Version::new(1, 2, 3));
        assert_eq!(v("1.2.3+build.5"), Version::new(1, 2, 3));
        assert!(Version::parse("1.2").is_none());
        assert!(Version::parse("1.2.3.4").is_none());
        assert!(Version::parse("01x.2.3").is_none());
        let mut list: Vec<Version> = ["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "0.9.9"]
            .iter()
            .map(|s| v(s))
            .collect();
        list.sort();
        let sorted: Vec<String> = list.iter().map(|v| v.to_string()).collect();
        assert_eq!(sorted, ["0.9.9", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]);
    }

    #[test]
    fn caret_requirements() {
        assert!(m("1.2.3", "1.2.3"));
        assert!(m("^1.2.3", "1.9.0"));
        assert!(!m("^1.2.3", "2.0.0"));
        assert!(!m("^1.2.3", "1.2.2"));
        assert!(m("^0.2.3", "0.2.9"));
        assert!(!m("^0.2.3", "0.3.0"));
        assert!(m("^0.0.3", "0.0.3"));
        assert!(!m("^0.0.3", "0.0.4"));
        assert!(m("^0.0", "0.0.7"));
        assert!(!m("^0.0", "0.1.0"));
        assert!(m("^1", "1.99.0"));
        assert!(m("0.4", "0.4.20"));
        assert!(!m("0.4", "0.5.0"));
    }

    #[test]
    fn tilde_wildcard_and_comparisons() {
        assert!(m("~1.2.3", "1.2.9"));
        assert!(!m("~1.2.3", "1.3.0"));
        assert!(m("~1.2", "1.2.0"));
        assert!(m("~1", "1.7.0"));
        assert!(!m("~1", "2.0.0"));
        assert!(m("*", "3.4.5"));
        assert!(m("1.*", "1.4.5"));
        assert!(!m("1.*", "2.0.0"));
        assert!(m("1.2.*", "1.2.0"));
        assert!(m(">= 1.2.3", "1.2.3"));
        assert!(!m(">1.2.3", "1.2.3"));
        assert!(m(">1.2", "1.3.0"));
        assert!(!m(">1.2", "1.2.9"));
        assert!(m("<1.2.3", "1.2.2"));
        assert!(!m("<1.2", "1.2.0"));
        assert!(m("<=1.2", "1.2.9"));
        assert!(m("=1.2.3", "1.2.3"));
        assert!(!m("=1.2.3", "1.2.4"));
        assert!(m("=1.2", "1.2.4"));
    }

    #[test]
    fn compound_and_alternative_ranges() {
        assert!(m(">= 1.2.3, < 1.3", "1.2.5"));
        assert!(!m(">= 1.2.3, < 1.3", "1.3.0"));
        assert!(!m(">= 1.2.3, < 1.3", "1.2.2"));
        assert!(m(">=0.9.1, <0.10.0", "0.9.5"));
        assert!(m("^0.8.1 || >= 0.9.2", "0.8.4"));
        assert!(m("^0.8.1 || >= 0.9.2", "1.0.0"));
        assert!(!m("^0.8.1 || >= 0.9.2", "0.9.0"));
        assert!(VersionReq::parse(">= 1.2.x").is_none());
        assert!(VersionReq::parse("bogus").is_none());
        assert!(VersionReq::parse("1.2.3.4").is_none());
    }

    #[test]
    fn pre_releases_follow_cargo_and_range_rules() {
        // Cargo: a pre-release is only picked when asked for.
        assert!(!m("^1.0.0", "1.1.0-beta.1"));
        assert!(m("^1.0.0-beta.1", "1.0.0-beta.2"));
        assert!(!m("^1.0.0-beta.1", "1.0.1-beta.1"));
        assert!(!m(">= 1.0.0", "2.0.0-rc.1"));
        // RustSec ranges: plain membership.
        let r = VersionReq::parse(">= 1.0.0").unwrap();
        assert!(r.contains(&v("2.0.0-rc.1")));
        assert!(!r.contains(&v("1.0.0-rc.1")));
        // A caret range stops before the next major's pre-releases.
        assert!(!VersionReq::parse("^1.2").unwrap().contains(&v("2.0.0-alpha")));
    }
}
