//! Semantic versions and Cargo/RustSec version requirements (`forge audit`, `forge outdated`).
//! Bare versions are caret requirements; `,` combines comparators and `||` separates alternatives.

use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

fn is_ident_part(p: &str) -> bool {
    !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Numeric part: semver forbids leading zeros (`01`).
fn num(s: &str) -> Option<u64> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && !(s.len() > 1 && s.starts_with('0'))).then(|| s.parse().ok()).flatten()
}

fn parse_pre(s: &str) -> Option<Vec<Ident>> {
    s.split('.')
        .map(|p| {
            if !is_ident_part(p) {
                None
            } else if p.bytes().all(|b| b.is_ascii_digit()) {
                num(p).map(Ident::Num)
            } else {
                Some(Ident::Alpha(p.to_string()))
            }
        })
        .collect()
}

/// Drops valid `+build` metadata (dot-separated ASCII alphanumeric/hyphen identifiers).
fn strip_build(s: &str) -> Option<&str> {
    let Some((version, build)) = s.split_once('+') else { return Some(s) };
    build.split('.').all(is_ident_part).then_some(version)
}

/// Compares pre-release tags the semver way: empty (release) sorts after any pre-release.
fn cmp_pre(a: &[Ident], b: &[Ident]) -> Ordering {
    a.is_empty().cmp(&b.is_empty()).then_with(|| a.cmp(b))
}

impl Version {
    /// Parses `1.2.3`, `1.2.3-rc.1`, or `1.2.3+build` (dropping build metadata).
    pub fn parse(s: &str) -> Option<Version> {
        let s = strip_build(s.trim())?;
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

impl Ord for Version {
    fn cmp(&self, other: &Version) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| cmp_pre(&self.pre, &other.pre))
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
    let wild = |p: &str| matches!(p, "*" | "x" | "X");
    if wild(rest) {
        return op.is_none().then_some(None);
    }
    // Build metadata and pre-releases require a full major.minor.patch version.
    let has_build = rest.contains('+');
    let rest = strip_build(rest)?;
    let (core, pre) = match rest.split_once('-') {
        Some((c, p)) => (c, parse_pre(p)?),
        None => (rest, Vec::new()),
    };
    let parts: Vec<&str> = core.split('.').collect();
    let (major, minor, patch, wildcard) = match parts.as_slice() {
        [ma] => (num(*ma)?, None, None, false),
        [ma, mi] if wild(*mi) => (num(*ma)?, None, None, true),
        [ma, mi] => (num(*ma)?, Some(num(*mi)?), None, false),
        [ma, mi, pa] if wild(*mi) && wild(*pa) => (num(*ma)?, None, None, true),
        [ma, mi, pa] if !wild(*mi) && wild(*pa) => (num(*ma)?, Some(num(*mi)?), None, true),
        [ma, mi, pa] if !wild(*mi) => (num(*ma)?, Some(num(*mi)?), Some(num(*pa)?), false),
        _ => return None,
    };
    if (has_build || !pre.is_empty()) && patch.is_none() {
        return None;
    }
    let op = match (op, wildcard) {
        (None | Some(Op::Exact), true) => Op::Wildcard,
        (None, false) => Op::Caret,
        (Some(op), _) => op,
    };
    Some(Some(Comparator { op, major, minor, patch, pre }))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Bound {
    Unbounded,
    Inclusive(Version),
    Exclusive(Version),
}

impl Comparator {
    fn lower(&self) -> Version {
        Version { major: self.major, minor: self.minor.unwrap_or(0), patch: self.patch.unwrap_or(0), pre: self.pre.clone() }
    }

    /// Cargo comparator test (pre-release opt-in handled by `VersionReq::matches`).
    fn matches_cargo(&self, v: &Version) -> bool {
        let exact = || {
            v.major == self.major && self.minor.is_none_or(|m| v.minor == m) && self.patch.is_none_or(|p| v.patch == p) && cmp_pre(&v.pre, &self.pre) == Ordering::Equal
        };
        let cmp_parts = || -> Option<Ordering> {
            if v.major != self.major {
                return Some(v.major.cmp(&self.major));
            }
            let minor = self.minor?;
            if v.minor != minor {
                return Some(v.minor.cmp(&minor));
            }
            let patch = self.patch?;
            if v.patch != patch {
                return Some(v.patch.cmp(&patch));
            }
            Some(cmp_pre(&v.pre, &self.pre))
        };
        match self.op {
            // Wildcards compare pre-releases like `=` (Cargo/semver behavior).
            Op::Exact | Op::Wildcard => exact(),
            Op::Greater => cmp_parts() == Some(Ordering::Greater),
            Op::GreaterEq => exact() || cmp_parts() == Some(Ordering::Greater),
            Op::Less => cmp_parts() == Some(Ordering::Less),
            Op::LessEq => exact() || cmp_parts() == Some(Ordering::Less),
            Op::Tilde => {
                v.major == self.major
                    && self.minor.is_none_or(|m| v.minor == m)
                    && self.patch.map_or(Ordering::Equal, |p| v.patch.cmp(&p)).then_with(|| cmp_pre(&v.pre, &self.pre)) != Ordering::Less
            }
            Op::Caret => {
                if v.major != self.major {
                    return false;
                }
                let Some(minor) = self.minor else { return true };
                let Some(patch) = self.patch else {
                    return if self.major > 0 { v.minor >= minor } else { v.minor == minor };
                };
                if self.major > 0 {
                    (v.minor, v.patch).cmp(&(minor, patch)).then_with(|| cmp_pre(&v.pre, &self.pre)) != Ordering::Less
                } else if minor > 0 {
                    v.minor == minor && v.patch.cmp(&patch).then_with(|| cmp_pre(&v.pre, &self.pre)) != Ordering::Less
                } else {
                    v.minor == minor && v.patch == patch && cmp_pre(&v.pre, &self.pre) != Ordering::Less
                }
            }
        }
    }

    /// RustSec (`rustsec::osv`) range bounds: missing parts default to 0, plain version order.
    fn rustsec_bounds(&self) -> (Bound, Bound) {
        let lo = self.lower();
        let major = self.major;
        // Past `u64::MAX` there is no next breaking version, so the upper bound stays open.
        let pre_zero = |major, minor, patch| Bound::Exclusive(Version { major, minor, patch, pre: vec![Ident::Num(0)] });
        let next_major = || major.checked_add(1).map_or(Bound::Unbounded, |major| pre_zero(major, 0, 0));
        let next_minor = |m: u64| m.checked_add(1).map_or_else(next_major, |m| pre_zero(major, m, 0));
        let caret_end = || match (self.minor, self.patch) {
            (Some(0), Some(p)) if major == 0 => p.checked_add(1).map_or_else(|| next_minor(0), |p| pre_zero(0, 0, p)),
            (Some(m), _) if major == 0 => next_minor(m),
            _ => next_major(),
        };
        let tilde_end = || match self.minor {
            Some(m) => next_minor(m),
            None => next_major(),
        };
        match self.op {
            Op::Exact => (Bound::Inclusive(lo.clone()), Bound::Inclusive(lo)),
            Op::Greater => (Bound::Exclusive(lo), Bound::Unbounded),
            Op::GreaterEq => (Bound::Inclusive(lo), Bound::Unbounded),
            Op::Less => (Bound::Unbounded, Bound::Exclusive(lo)),
            Op::LessEq => (Bound::Unbounded, Bound::Inclusive(lo)),
            Op::Caret => (Bound::Inclusive(lo), caret_end()),
            Op::Tilde | Op::Wildcard => (Bound::Inclusive(lo), tilde_end()),
        }
    }

    fn rustsec_contains(&self, v: &Version) -> bool {
        let (start, end) = self.rustsec_bounds();
        let after = match &start {
            Bound::Unbounded => true,
            Bound::Inclusive(s) => v >= s,
            Bound::Exclusive(s) => v > s,
        };
        let before = match &end {
            Bound::Unbounded => true,
            Bound::Inclusive(e) => v <= e,
            Bound::Exclusive(e) => v < e,
        };
        after && before
    }
}

impl VersionReq {
    /// Parses `>= 1.2.3, < 2`, `^0.4`, `~1.2`, `1.*`, `= 1.0.0 || >= 2.1`.
    pub fn parse(s: &str) -> Option<VersionReq> {
        let alternatives = s
            .split("||")
            .map(|alt| {
                alt.split(',').map(parse_comparator).try_fold(Vec::new(), |mut set, c| {
                    if let Some(c) = c? {
                        set.push(c);
                    }
                    Some(set)
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(VersionReq { alternatives, text: s.trim().to_string() })
    }

    /// Cargo semantics: all comparators hold and pre-releases require a comparator
    /// naming a pre-release on the same `major.minor.patch`.
    pub fn matches(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| {
            set.iter().all(|c| c.matches_cargo(v))
                && (!v.is_pre() || set.iter().any(|c| !c.pre.is_empty() && (c.major, c.minor, c.patch) == (v.major, Some(v.minor), Some(v.patch))))
        })
    }

    /// RustSec range membership for `patched`/`unaffected` (plain order, pre-releases included).
    pub fn rustsec_contains(&self, v: &Version) -> bool {
        self.alternatives.iter().any(|set| set.iter().all(|c| c.rustsec_contains(v)))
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

    fn v(s: &str) -> Version { Version::parse(s).unwrap() }
    fn rs(req: &str, ver: &str) -> bool { VersionReq::parse(req).unwrap().rustsec_contains(&v(ver)) }

    #[test]
    fn parses_and_orders_versions() {
        let mk = |major, minor, patch| Version { major, minor, patch, pre: Vec::new() };
        assert_eq!((v("1.2.3"), v("1.2.3+build.5"), v("1.2.3+build-5.x"), v("0.0.0")), (mk(1, 2, 3), mk(1, 2, 3), mk(1, 2, 3), mk(0, 0, 0)));
        assert_eq!((v("1.2.3-0").to_string(), v("1.2.3-0a").to_string()), ("1.2.3-0".into(), "1.2.3-0a".into()));
        for bad in ["1.2", "1.2.3.4", "01x.2.3", "01.2.3", "1.02.3", "1.2.03", "1.2.3-01", "1.2.3-rc.007", "1.2.3+", "1.2.3+a..b", "1.2.3+a.", "1.2.3+a+b", "1.2.3+é", "1.2.3-"] {
            assert!(Version::parse(bad).is_none(), "{bad}");
        }
        for bad in [">= 01.2", ">= 1.2.3+", "1+b", "1.2+b", "~1.*.3", ">=1.2.x.4", "bogus", "1.2.3.4"] {
            assert!(VersionReq::parse(bad).is_none(), "{bad}");
        }
        assert!(VersionReq::parse("1.2.3+b").is_some());
        let mut list: Vec<Version> = ["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "0.9.9"].into_iter().map(v).collect();
        list.sort();
        let sorted: Vec<String> = list.iter().map(ToString::to_string).collect();
        assert_eq!(sorted, ["0.9.9", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]);
    }

    #[test]
    fn cargo_matching() {
        for &(req, ver, want) in &[
            ("1.2.3", "1.2.3", true), ("^1.2.3", "1.9.0", true), ("^1.2.3", "2.0.0", false), ("^1.2.3", "1.2.2", false),
            ("^0.2.3", "0.2.9", true), ("^0.2.3", "0.3.0", false), ("^0.0.3", "0.0.3", true), ("^0.0.3", "0.0.4", false),
            ("^0.0", "0.0.7", true), ("^0.0", "0.1.0", false), ("^1", "1.99.0", true), ("0.4", "0.4.20", true), ("0.4", "0.5.0", false),
            ("~1.2.3", "1.2.9", true), ("~1.2.3", "1.3.0", false), ("~1.2", "1.2.0", true), ("~1", "1.7.0", true), ("~1", "2.0.0", false),
            ("*", "3.4.5", true), ("1.*", "1.4.5", true), ("1.*", "2.0.0", false), ("1.2.*", "1.2.0", true),
            (">= 1.2.3", "1.2.3", true), (">1.2.3", "1.2.3", false), (">1.2", "1.3.0", true), (">1.2", "1.2.9", false),
            ("<1.2.3", "1.2.2", true), ("<1.2", "1.2.0", false), ("<=1.2", "1.2.9", true), ("=1.2.3", "1.2.3", true), ("=1.2.3", "1.2.4", false), ("=1.2", "1.2.4", true),
            ("~1.*", "1.9.0", true), ("~1.*", "2.0.0", false), ("^1.*", "1.9.0", true), ("^1.*", "2.0.0", false),
            (">1.*", "2.0.0", true), (">1.*", "1.9.9", false), (">= 1.x", "1.0.0", true), (">= 1.x", "0.9.9", false),
            ("<1.*", "0.9.9", true), ("<1.*", "1.0.0", false), ("<=1.*", "1.9.9", true), ("<=1.*", "2.0.0", false),
            ("~1.2.*", "1.2.9", true), ("~1.2.*", "1.3.0", false), (">1.2.*", "1.3.0", true), (">1.2.*", "1.2.9", false),
            (">= 1.2.x", "1.2.0", true), (">= 1.2.x", "1.1.9", false), ("<1.2.*", "1.1.9", true), ("<1.2.*", "1.2.0", false),
            ("<=1.2.*", "1.2.9", true), ("<=1.2.*", "1.3.0", false), (">=1.x", "1.0.0-alpha", false),
            (">= 1.2.3, < 1.3", "1.2.5", true), (">= 1.2.3, < 1.3", "1.3.0", false), (">= 1.2.3, < 1.3", "1.2.2", false),
            (">=0.9.1, <0.10.0", "0.9.5", true), ("^0.8.1 || >= 0.9.2", "0.8.4", true), ("^0.8.1 || >= 0.9.2", "1.0.0", true), ("^0.8.1 || >= 0.9.2", "0.9.0", false),
            ("^1.0.0", "1.1.0-beta.1", false), ("^1.0.0-beta.1", "1.0.0-beta.2", true), ("^1.0.0-beta.1", "1.0.1-beta.1", false), (">= 1.0.0", "2.0.0-rc.1", false),
            (">1.2, >=1.3.0-alpha", "1.3.0-alpha", true), ("<2, >=2.0.0-alpha", "2.0.0-alpha", false), ("<2, >=1.9.0-alpha", "1.9.0-alpha", true),
            ("<=1.2, >=1.3.0-alpha", "1.3.0-alpha", false), (">=1.2, <=1.3.0-beta", "1.3.0-alpha", true),
            ("~1.2.3-alpha", "1.2.3-beta", true), ("~1.2.3-beta", "1.2.3-alpha", false), ("=1.2.3-alpha", "1.2.3-alpha", true),
            ("^1.2.3-alpha", "1.2.3-alpha", true), ("1.*, ^1.2.3-alpha", "1.2.3-alpha", false),
            ("1.2.*, >=1.2.3-alpha", "1.2.3-alpha", false), ("1.*, =1.2.3-rc.1", "1.2.3-rc.1", false), ("1.*, ^1.2.3-alpha", "1.2.3", true),
        ] {
            assert_eq!(VersionReq::parse(req).unwrap_or_else(|| panic!("bad req {req}")).matches(&v(ver)), want, "{req} vs {ver}");
        }
    }

    #[test]
    fn rustsec_matching_and_u64_max_bounds() {
        for &(req, ver, want) in &[
            ("<= 1.2", "1.2.0", true), ("<= 1.2", "1.2.1", false), ("> 1.2", "1.2.1", true), ("> 1.2", "1.2.0", false),
            ("= 1.2", "1.2.0", true), ("= 1.2", "1.2.5", false), ("< 1.2", "1.2.0", false),
            (">= 1.0.0", "2.0.0-rc.1", true), (">= 1.0.0", "1.0.0-rc.1", false),
            ("^1.2", "1.9.0", true), ("^1.2", "2.0.0-0", false), ("^1.2", "2.0.0-alpha", false), ("^1.2", "2.0.0", false),
            ("^0.2.3", "0.2.9", true), ("^0.2.3", "0.3.0-alpha", false), ("^0.2.3", "0.3.0", false),
            ("^0.0.3", "0.0.3", true), ("^0.0.3", "0.0.4-alpha", false), ("^0.0.3", "0.0.4", false),
            ("~1.2", "1.2.9", true), ("~1.2", "1.3.0-0", false), ("~1.2", "1.3.0-alpha", false), ("~1.2", "1.3.0", false),
            ("~1.2.3", "1.2.9", true), ("~1.2.3", "1.3.0-alpha", false), ("~1.2.3", "1.3.0", false),
            (">= 0.6.14, < 1.0.0", "0.9.0", true), (">= 0.6.14, < 1.0.0", "1.0.0", false),
        ] {
            assert_eq!(rs(req, ver), want, "{req} vs {ver}");
        }
        let m = u64::MAX;
        for (req, ver, want) in [
            (format!("^{m}.0.0"), format!("{m}.5.0"), true), (format!("~{m}"), format!("{m}.1.0"), true),
            (format!("~1.{m}"), format!("1.{m}.7"), true), (format!("~1.{m}"), "1.0.0".into(), false),
            (format!("^0.0.{m}"), format!("0.0.{m}"), true), (format!("^0.0.{m}"), "0.1.0".into(), false),
            (format!("^0.{m}"), format!("0.{m}.3"), true), (format!("^0.{m}"), "1.0.0".into(), false),
        ] {
            assert_eq!(rs(&req, &ver), want, "{req} vs {ver}");
        }
    }
}
