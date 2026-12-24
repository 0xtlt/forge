//! Build-store cache-miss explanation (`--explain-misses` and `forge store explain`).
//! Records item digests per unit; all untrusted record fields pass through [`printable`].

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::SystemTime;

use crate::store::{esc, unesc};
use crate::wrapper::{BACKEND_REUSE_EVENT, IMPURE_EVENT, PACK_EVENT, PACK_RESTORED, PACK_SKIPPED, PACK_STORED};

pub(crate) const MAX_RECORDS: usize = 256;
pub(crate) const STORE_EXPLAIN_HELP: &str = "how the stored variants of a package differ (units recorded by --explain-misses builds)";
const NO_RECORD_HINT: &str = "key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store";

/// Escapes control characters, line/tab breaks, and Unicode bidi/separator chars for safe terminal output.
pub(crate) fn printable(s: &str) -> Cow<'_, str> {
    fn hidden(c: char) -> bool {
        c.is_control()
            || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{200e}' | '\u{200f}' | '\u{061c}' | '\u{2028}' | '\u{2029}')
    }
    if !s.chars().any(hidden) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        if hidden(c) {
            let _ = write!(out, "{}", c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

const DERIVED: &[&str] = &["dependencies", "metadata"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub dim: &'static str,
    pub key: String,
    pub digest: String,
    pub shown: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyRecord {
    pub package: String,
    pub version: String,
    pub crate_name: String,
    pub kind: String,
    pub source: String,
    pub items: Vec<(String, String, String, String)>,
}

impl KeyRecord {
    pub(crate) fn new(package: &str, version: &str, crate_name: &str, kind: &str, source: &str, items: Vec<Item>) -> KeyRecord {
        let items = items.into_iter().map(|i| (i.dim.to_owned(), i.key, i.digest, i.shown)).collect();
        KeyRecord { package: package.into(), version: version.into(), crate_name: crate_name.into(), kind: kind.into(), source: source.into(), items }
    }

    pub(crate) fn to_text(&self) -> String {
        let mut s = String::from("forge-key\t1\n");
        let _ = writeln!(s, "unit\t{}\t{}\t{}\t{}\t{}", esc(&self.package), esc(&self.version), esc(&self.crate_name), esc(&self.kind), esc(&self.source));
        for (dim, key, digest, shown) in &self.items {
            let _ = writeln!(s, "item\t{}\t{}\t{digest}\t{}", esc(dim), esc(key), esc(shown));
        }
        s.push_str("end\n");
        s
    }

    pub(crate) fn parse(text: &str) -> Option<KeyRecord> {
        let mut lines = text.lines();
        if lines.next()? != "forge-key\t1" {
            return None;
        }
        let (mut r, mut ended) = (KeyRecord::default(), false);
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["unit", package, version, crate_name, kind, source] => {
                    let items = std::mem::take(&mut r.items);
                    r = KeyRecord { package: unesc(package), version: unesc(version), crate_name: unesc(crate_name), kind: unesc(kind), source: unesc(source), items };
                }
                ["item", dim, key, digest, shown] => r.items.push((unesc(dim), unesc(key), digest.to_string(), unesc(shown))),
                ["end"] => ended = true,
                _ => return None,
            }
        }
        ended.then_some(r)
    }

    pub(crate) fn same_target(&self, other: &KeyRecord) -> bool {
        (&self.package, &self.version, &self.crate_name, &self.kind, &self.source)
            == (&other.package, &other.version, &other.crate_name, &other.kind, &other.source)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub dim: String,
    pub what: Vec<String>,
}

pub(crate) const RUSTC: (&str, &str) = ("toolchain", "rustc");

fn rustc_change(now: &[&str], stored: &[&str]) -> &'static str {
    if !now.is_empty() && now == stored { "rustc path or launcher changed (`rustc -vV` output is the same)" } else { "rustc changed" }
}

pub(crate) fn diff(now: &KeyRecord, stored: &KeyRecord) -> Vec<Change> {
    type Groups<'a> = Vec<((&'a str, &'a str), (Vec<&'a str>, Vec<&'a str>))>;
    fn groups(r: &KeyRecord) -> Groups<'_> {
        let mut out: Groups = Vec::new();
        for (dim, key, digest, shown) in &r.items {
            let id = (dim.as_str(), key.as_str());
            let at = out.iter().position(|(k, _)| *k == id).unwrap_or_else(|| {
                out.push((id, (Vec::new(), Vec::new())));
                out.len() - 1
            });
            out[at].1.0.push(digest);
            if !shown.is_empty() {
                out[at].1.1.push(shown);
            }
        }
        out
    }
    let (a, b) = (groups(now), groups(stored));
    let label = |key: &str, shown: &[&str]| if shown.is_empty() { key.to_owned() } else { format!("{key}={}", shown.join(",")) };
    let mut changes: Vec<Change> = Vec::new();
    let mut add = |dim: &str, what: String| match changes.iter_mut().find(|c| c.dim == dim) {
        Some(c) => c.what.push(what),
        None => changes.push(Change { dim: dim.to_owned(), what: vec![what] }),
    };
    for ((dim, key), (digests, shown)) in &a {
        match b.iter().find(|(id, _)| id == &(*dim, *key)) {
            None => add(dim, format!("added {}", label(key, shown))),
            Some((_, (old, _))) if old == digests => {}
            Some((_, (_, old_shown))) if (*dim, *key) == RUSTC => add(dim, rustc_change(shown, old_shown).to_owned()),
            Some((_, (_, old_shown))) if !shown.is_empty() && !old_shown.is_empty() && old_shown != shown => {
                add(dim, format!("{key}: {} → {}", old_shown.join(","), shown.join(",")));
            }
            Some(_) => add(dim, format!("{key} changed")),
        }
    }
    for ((dim, key), (_, shown)) in &b {
        if !a.iter().any(|(id, _)| id == &(*dim, *key)) {
            add(dim, format!("removed {}", label(key, shown)));
        }
    }
    changes
}

pub(crate) fn closest(now: &KeyRecord, stored: &[KeyRecord]) -> Option<Vec<Change>> {
    stored
        .iter()
        .filter(|r| r.same_target(now))
        .map(|r| diff(now, r))
        .min_by_key(|c| (c.len(), c.iter().map(|c| c.what.len()).sum::<usize>()))
}

const NEXT: char = '\x1e';
const WHAT: char = '\x1f';
const AND: char = '\x1d';

pub(crate) fn encode(changes: &[Change]) -> String {
    let mut out = String::new();
    for c in changes {
        if !out.is_empty() {
            out.push(NEXT);
        }
        let what: Vec<Cow<'_, str>> = c.what.iter().take(8).map(|w| printable(w)).collect();
        let _ = write!(out, "{}{WHAT}{}", printable(&c.dim), what.join(&AND.to_string()));
    }
    out
}

pub(crate) fn new_unit(package: &str, version: &str) -> String {
    encode(&[Change { dim: "new".into(), what: vec![format!("{package} {version}").trim().to_owned()] }])
}

pub(crate) fn sources(what: &str) -> String {
    encode(&[Change { dim: "sources".into(), what: vec![what.to_owned()] }])
}

pub(crate) fn readable(detail: &str) -> String {
    detail.split('\t').map(|f| printable(&f.replace(NEXT, "; ").replace(WHAT, ": ").replace(AND, ", ")).into_owned()).collect::<Vec<_>>().join("\t")
}

type Tally = BTreeMap<String, (usize, BTreeMap<String, usize>)>;

pub(crate) fn summary(log: &str) -> Option<String> {
    let (mut compiled, mut dims) = (0, Tally::new());
    let (mut impure, mut reused): (Vec<(&str, &str, &str)>, BTreeMap<&str, bool>) = (Vec::new(), BTreeMap::new());
    let mut note = |dim: &str, what: &str| {
        let entry = dims.entry(dim.to_owned()).or_default();
        entry.0 += 1;
        for change in what.split(AND).filter(|c| !c.is_empty()) {
            *entry.1.entry(change.to_owned()).or_default() += 1;
        }
    };
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let &[kind, _, _, _, detail] = f.as_slice() else { continue };
        match kind {
            "miss" => {
                compiled += 1;
                if !detail.starts_with("stored") {
                    note("not stored", detail);
                }
            }
            IMPURE_EVENT => {
                let (who, outcome) = detail.split_once(WHAT).unwrap_or((detail, ""));
                impure.push((f[1], who, outcome));
            }
            BACKEND_REUSE_EVENT => *reused.entry(f[1]).or_default() |= detail.starts_with("local "),
            "explain" => {
                let parts: Vec<(&str, &str)> = detail.split(NEXT).filter_map(|p| p.split_once(WHAT)).collect();
                if parts.iter().all(|(dim, _)| DERIVED.contains(dim)) {
                    let deps = parts.iter().find(|(dim, _)| *dim == "dependencies").map_or("", |p| p.1);
                    note("dependencies only", deps);
                    continue;
                }
                for (dim, what) in parts.iter().filter(|(dim, _)| !DERIVED.contains(dim)) {
                    note(dim, what);
                }
            }
            _ => {}
        }
    }
    if compiled == 0 {
        return None;
    }
    let mut rows: Vec<_> = dims.iter().collect();
    rows.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    let mut s = format!("forge: why {compiled} {} compiled (--explain-misses):", if compiled == 1 { "unit was" } else { "units were" });
    if rows.is_empty() {
        s += "\nforge:   (nothing recorded: no unit could be compared)";
    }
    for (dim, (units, whats)) in rows.iter().take(8) {
        let mut whats: Vec<(&String, &usize)> = whats.iter().collect();
        whats.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let label = match dim.as_str() {
            "new" => "nothing stored to compare with".to_owned(),
            "dependencies only" => "only dependencies differ".to_owned(),
            "sources" => "sources or env!() values".to_owned(),
            other => printable(other).into_owned(),
        };
        let _ = write!(s, "\nforge: {units:>6}  {label}");
        for (i, (what, n)) in whats.iter().take(2).enumerate() {
            let _ = write!(s, "{}{}", if i == 0 { ": " } else { ", " }, printable(what));
            if *n != units && dim.as_str() != "new" {
                let _ = write!(s, " ({n})");
            }
        }
        if whats.len() > 2 {
            let _ = write!(s, ", +{} other", whats.len() - 2);
        }
    }
    if rows.len() > 8 {
        let _ = write!(s, "\nforge:         {} more dimensions", rows.len() - 8);
    }
    if !impure.is_empty() {
        let _ = write!(s, "\nforge: impure proc-macros the compiled units can see (provider, dependency chain, matched symbols):");
        for (krate, who, outcome) in impure.iter().take(8) {
            let _ = write!(s, "\nforge:   {}: {}: {}", printable(krate), printable(who), printable(outcome));
        }
        if impure.len() > 8 {
            let _ = write!(s, "\nforge:   +{} other", impure.len() - 8);
        }
    }
    if !reused.is_empty() {
        let local = reused.values().filter(|l| **l).count();
        let _ = write!(
            s,
            "\nforge: {} of them reused optimized backend code ({local} from local records): rustc ran, the optimizer and code generator did not; not counted as store hits",
            reused.len(),
        );
    }
    if dims.contains_key("new") {
        let _ = write!(s, "\nforge: hint: {NO_RECORD_HINT}: build once with it where the other units were stored");
    }
    Some(s)
}

pub(crate) fn pack_summary(log: &str) -> Option<String> {
    let (mut stored, mut bytes, mut restored) = (0usize, 0u64, 0usize);
    let mut skipped: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for line in log.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let &[PACK_EVENT, krate, size, _, detail] = f.as_slice() else { continue };
        if let Some(why) = detail.strip_prefix(PACK_SKIPPED) {
            skipped.entry(why).or_default().push(krate);
        } else if detail == PACK_STORED {
            stored += 1;
            bytes += size.parse::<u64>().unwrap_or(0);
        } else if detail == PACK_RESTORED {
            restored += 1;
        }
    }
    let count: usize = skipped.values().map(Vec::len).sum();
    if stored + restored + count == 0 {
        return None;
    }
    let mut s = format!("forge: incremental packs: {stored} stored ({}), {restored} restored, {count} skipped", crate::size::human(bytes));
    let mut rows: Vec<_> = skipped.into_iter().collect();
    rows.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
    for (why, crates) in rows {
        let _ = write!(s, "\nforge: {:>6}  {}: {}", crates.len(), printable(why), printable(&crates[..crates.len().min(3)].join(", ")));
        if crates.len() > 3 {
            let _ = write!(s, ", +{} other", crates.len() - 3);
        }
    }
    Some(s)
}

pub(crate) fn report(package: &str, version: Option<&str>, records: &[(SystemTime, KeyRecord)]) -> String {
    let mut groups: Vec<(&KeyRecord, Vec<(SystemTime, &KeyRecord)>)> = Vec::new();
    let mut sorted: Vec<_> = records.iter().filter(|(_, r)| version.is_none_or(|v| r.version == v)).collect();
    sorted.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
    for (time, r) in sorted {
        match groups.iter_mut().find(|(first, _)| first.same_target(r)) {
            Some((_, list)) => list.push((*time, r)),
            None => groups.push((r, vec![(*time, r)])),
        }
    }
    if groups.is_empty() {
        let which = version.map_or(String::new(), |v| format!(" {v}"));
        let spec = printable(package).into_owned() + &printable(&which);
        return format!("no stored unit of {spec} has a key record\nhint: {NO_RECORD_HINT}: build with it, then run `forge store explain` again\n");
    }
    let ago = |t: SystemTime| match SystemTime::now().duration_since(t).map_or(0, |d| d.as_secs()) {
        s @ 0..120 => format!("{s} s ago"),
        s @ 120..7200 => format!("{} min ago", s / 60),
        s @ 7200..172800 => format!("{} h ago", s / 3600),
        s => format!("{} days ago", s / 86400),
    };
    let mut s = String::new();
    for (newest, list) in &groups {
        let source = newest.source.rsplit(['/', '\\']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("/");
        let kind = [newest.kind.as_str(), &source].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(", ");
        let kind = if kind.is_empty() { kind } else { format!(" ({kind})") };
        let _ = writeln!(
            s,
            "{} {} `{}`{}: {} stored variant{}",
            printable(&newest.package), printable(&newest.version), printable(&newest.crate_name), printable(&kind),
            list.len(), if list.len() == 1 { "" } else { "s" }
        );
        for (i, (time, r)) in list.iter().enumerate() {
            if i == 0 {
                let _ = writeln!(s, "  newest, {}", ago(*time));
                continue;
            }
            let what: Vec<String> = diff(newest, r)
                .iter()
                .map(|c| {
                    let more = if c.what.len() > 4 { format!(", {} more", c.what.len() - 4) } else { String::new() };
                    format!("{}: {}{more}", printable(&c.dim), printable(&c.what[..c.what.len().min(4)].join(", ")))
                })
                .collect();
            let what = if what.is_empty() { "same key inputs".to_owned() } else { what.join("; ") };
            let _ = writeln!(s, "  {}: the newest differs in {what}", ago(*time));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(dim: &'static str, key: &str, digest: &str, shown: &str) -> Item {
        Item { dim, key: key.into(), digest: digest.into(), shown: shown.into() }
    }
    fn rec(items: Vec<Item>) -> KeyRecord { KeyRecord::new("serde", "1.0.0", "serde", "lib", "src/lib.rs", items) }
    fn base() -> Vec<Item> {
        vec![
            item("toolchain", "rustc", "t1", ""), item("profile", "-C opt-level", "o3", "3"),
            item("features", "feature=\"std\"", "f", ""), item("dependencies", "serde_derive", "d1", ""),
            item("linker", "-C link-arg", "a", ""), item("linker", "-C link-arg", "b", ""),
        ]
    }

    #[test]
    fn record_roundtrip_diff_rustc_and_closest() {
        let r = KeyRecord::new("we\tird", "1.0.0", "c", "lib,test", "src/lib.rs", vec![item("env", "A\nB", "d", "x\ty")]);
        assert_eq!(KeyRecord::parse(&r.to_text()), Some(r.clone()));
        for bad in [r.to_text().trim_end_matches("end\n").to_owned(), r.to_text().replace("item\t", "what\t"), "forge-manifest\t1\nend\n".into()] {
            assert_eq!(KeyRecord::parse(&bad), None);
        }
        let now = rec(base());
        assert_eq!(diff(&now, &rec(base())), vec![]);
        let mut other = base();
        other[0].digest = "t2".into();
        other[1] = item("profile", "-C opt-level", "o0", "0");
        other[2] = item("features", "feature=\"alloc\"", "f", "");
        other[5].digest = "c".into();
        other.push(item("codegen flags", "-C target-cpu", "n", "native"));
        assert_eq!(diff(&now, &rec(other)), vec![
            Change { dim: "toolchain".into(), what: vec!["rustc changed".into()] },
            Change { dim: "profile".into(), what: vec!["-C opt-level: 0 → 3".into()] },
            Change { dim: "features".into(), what: vec!["added feature=\"std\"".into(), "removed feature=\"alloc\"".into()] },
            Change { dim: "linker".into(), what: vec!["-C link-arg changed".into()] },
            Change { dim: "codegen flags".into(), what: vec!["removed -C target-cpu=native".into()] },
        ]);
        let rustc = |id, ver| { let mut i = base(); i[0] = item("toolchain", "rustc", id, ver); KeyRecord::parse(&rec(i).to_text()).unwrap() };
        let (r_now, r_empty) = (rustc("t1", "v1"), rustc("t2", ""));
        assert_eq!(diff(&r_now, &rustc("t2", "v1"))[0].what, ["rustc path or launcher changed (`rustc -vV` output is the same)"]);
        for (a, b, exp) in [(&r_now, rustc("t2", "v2"), Some("rustc changed")), (&r_now, r_empty.clone(), Some("rustc changed")), (&r_empty, r_now.clone(), Some("rustc changed")), (&r_now, rustc("t1", ""), None)] {
            assert_eq!(diff(a, &b).first().and_then(|c| c.what.first()).map(String::as_str), exp);
        }
        let (mut far, mut near, mut test, mut probe) = (base(), base(), rec(base()), rec(base()));
        (far[0].digest, far[1].digest, near[3].digest, test.kind, probe.source) = ("t2".into(), "o0".into(), "d2".into(), "test".into(), "$TARGET/build/p.rs".into());
        let stored = [rec(far), test, probe, rec(near)];
        assert_eq!(closest(&now, &stored), Some(vec![Change { dim: "dependencies".into(), what: vec!["serde_derive changed".into()] }]));
        assert_eq!(closest(&now, &stored[1..3]), None);
    }

    #[test]
    fn summaries_pack_summaries_and_escaping() {
        let pl = |k, sz, d: &str| format!("{PACK_EVENT}\t{k}\t{sz}\t0\t{d}\n");
        assert_eq!(pack_summary("miss\tapp\t10\t5\tstored\n"), None);
        let mut plog = format!("miss\tapp\t10\t5\tstored\n{}{}{}{}", pl("a", 1024, PACK_STORED), pl("b", 2048, PACK_STORED), pl("c", 0, PACK_RESTORED), pl("late", 0, &format!("{PACK_SKIPPED}names /x")));
        for k in ["d", "e", "f", "g", "h"] { plog += &pl(k, 0, &format!("{PACK_SKIPPED}has a build script")); }
        assert_eq!(pack_summary(&plog).as_deref(), Some("forge: incremental packs: 2 stored (3.0 KiB), 1 restored, 6 skipped\nforge:      5  has a build script: d, e, f, +2 other\nforge:      1  names /x: late"));

        let flags = encode(&[Change { dim: "codegen flags".into(), what: vec!["added -C target-cpu=native".into()] }, Change { dim: "dependencies".into(), what: vec!["a changed".into()] }]);
        let deps = encode(&[Change { dim: "dependencies".into(), what: ["a changed", "b", "c", "d"].map(str::to_string).into() }]);
        let prof = |w: &[&str]| encode(&[Change { dim: "profile".into(), what: w.iter().map(|s| s.to_string()).collect() }]);
        let ln = |k, d: &str| format!("{k}\tx\t0\t0\t{d}\n");
        let log = [
            ln("miss", "stored"), ln("explain", &flags), ln("miss", "stored"), ln("explain", &deps),
            ln("miss", "stored"), ln("explain", &new_unit("serde", "1.0.0")), ln("miss", "stored"), ln("explain", &new_unit("syn", "2.0.0")),
            ln("miss", "stored"), ln("explain", &prof(&["-C opt-level: 3 → 0", "removed -C strip=debuginfo"])),
            ln("miss", "stored"), ln("explain", &prof(&["removed -C strip=debuginfo"])), ln("miss", "incremental"), ln("hit", "clone"),
        ].concat();
        assert_eq!(summary(&log).unwrap(), format!(
            "forge: why 7 units were compiled (--explain-misses):\nforge:      2  nothing stored to compare with: serde 1.0.0, syn 2.0.0\n\
             forge:      2  profile: removed -C strip=debuginfo, -C opt-level: 3 → 0 (1)\nforge:      1  codegen flags: added -C target-cpu=native\n\
             forge:      1  only dependencies differ: a changed, b, +2 other\nforge:      1  not stored: incremental\n\
             forge: hint: {NO_RECORD_HINT}: build once with it where the other units were stored"
        ));
        assert_eq!(summary(&ln("hit", "clone")), None);
        assert_eq!(readable(&flags), "codegen flags: added -C target-cpu=native; dependencies: a changed");
        assert!(!summary(&[ln("miss", "stored"), ln("explain", &flags)].concat()).unwrap().contains("hint"));

        assert!(matches!(printable("-C opt-level: 3 → 0"), Cow::Borrowed(_)) && matches!(printable("café שלום ‍"), Cow::Borrowed(_)));
        assert_eq!(printable("a\x1b[2Jb\x1b]0;title\x07c\u{9b}31md\x7fe\nf\tg\u{1e}h"), "a\\u{1b}[2Jb\\u{1b}]0;title\\u{7}c\\u{9b}31md\\u{7f}e\\u{a}f\\u{9}g\\u{1e}h");
        for c in ['\u{202a}', '\u{202e}', '\u{2066}', '\u{2069}', '\u{200e}', '\u{200f}', '\u{061c}', '\u{2028}', '\u{2029}'] {
            assert_eq!(printable(&format!("x{c}y")), format!("x{}y", c.escape_unicode()));
        }
        let safe = |s: &str| !s.chars().any(|c| c.is_control() && c != '\n');
        let evil = "x\x1b]8;;https://evil.example\x07click\n\u{9b}2J";
        let crafted = |extra| KeyRecord::new(evil, evil, evil, evil, evil, if extra { vec![item("cfg", evil, "d1", evil), item("env", evil, "d2", "")] } else { vec![item("cfg", evil, "d1", evil)] });
        let (older, newest, now) = (crafted(false), crafted(true), SystemTime::now());
        assert_eq!(KeyRecord::parse(&newest.to_text()).as_ref(), Some(&newest));
        let shown = report(evil, Some(evil), &[(now, newest.clone()), (now - std::time::Duration::from_secs(60), older.clone())]);
        assert!(safe(&shown) && shown.lines().count() == 3 && shown.contains("the newest differs in env: added x\\u{1b}]8;;https://evil.example\\u{7}click\\u{a}\\u{9b}2J\n"));
        assert!(safe(&report(evil, None, &[])) && report(evil, None, &[]).lines().count() == 2);
        let detail = encode(&diff(&newest, &older));
        assert!(!detail.contains(['\t', '\n', '\x1b', '\u{9b}']));
        let s = summary(&format!("miss\tx\t0\t0\tstored\nexplain\tx\t0\t0\t{detail}\nmiss\tx\t0\t0\tstored\nexplain\tx\t0\t0\t{}\n", new_unit(evil, evil))).unwrap();
        assert!(safe(&s) && s.lines().count() == 4 && safe(&readable(&detail)) && safe(&readable(&new_unit(evil, evil))));
    }
}
