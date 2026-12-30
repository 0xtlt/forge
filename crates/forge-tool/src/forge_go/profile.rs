//! Which functions get Forge's code: those `--forge-go-only` names, or the
//! hot ones of a CPU profile, or all that match a shape.
//!
//! The profile is the file `FORGE_GO_PROFILE` names, a CPU profile as
//! `runtime/pprof` or `go test -cpuprofile` writes it, or, without that
//! setting, the one the go command gives the compiler (`-pgo`, which is also
//! how it takes a `default.pgo`), in either of its formats. The hot functions
//! are the heaviest ones that together have 99% of the weight, the threshold
//! Go's own inlining uses: of the time spent in the function itself for a
//! CPU profile, of the calls to it (with what they call) for the list of
//! call edges the go command makes of one.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

/// The patterns of `--forge-go-only`, for the helper.
pub(super) const ONLY_ENV: &str = "__FORGE_GO_ONLY";
/// The profile of `FORGE_GO_PROFILE` for the helper, or `off`, and the
/// BLAKE3 of what `forge go` read there.
pub(super) const PROFILE_ENV: &str = "__FORGE_GO_PROFILE";
pub(super) const DIGEST_ENV: &str = "__FORGE_GO_PROFILE_DIGEST";
/// The profile the go command gave the compiler, which passes it on.
const PGO_ENV: &str = "__FORGE_GO_PGO";

/// The first line of the edges `go tool preprofile` writes.
const PREPROFILE: &[u8] = b"GO PREPROFILE V1\n";
/// How much of the weight, in percent, hot functions have together.
const HOT_PERCENT: u128 = 99;
/// The largest profile read, also once decompressed.
const MAX_PROFILE: usize = 1 << 28;

/// The functions Forge compiles among those that match a shape.
#[derive(Debug, Default)]
pub(crate) enum Selection {
    #[default]
    All,
    /// Those a pattern matches.
    Only(Vec<String>),
    /// Those of a profile.
    Hot(HashSet<String>),
}

impl Selection {
    /// Why the function `name` (with its package) keeps Go's code alone, if
    /// it does.
    pub(crate) fn leaves_out(&self, name: &str) -> Option<&'static str> {
        match self {
            Selection::All => None,
            Selection::Only(patterns) => (!patterns.iter().any(|p| names(p, name))).then_some("not among --forge-go-only"),
            Selection::Hot(hot) => (!hot.contains(name)).then_some("cold in the profile"),
        }
    }
}

/// Whether `pattern` names `function`: by its package path and name, without
/// the directories of the path, or by its name alone. `*` stands for any
/// characters.
fn names(pattern: &str, function: &str) -> bool {
    let base = function.rsplit_once('/').map_or(function, |(_, base)| base);
    let alone = base.split_once('.').map_or(base, |(_, name)| name);
    [function, base, alone].iter().any(|name| glob(pattern.as_bytes(), name.as_bytes()))
}

fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    // After the last `*`, and where its match ends.
    let mut star = None;
    while t < text.len() {
        if pattern.get(p) == Some(&b'*') {
            p += 1;
            star = Some((p, t));
        } else if pattern.get(p) == Some(&text[t]) {
            p += 1;
            t += 1;
        } else if let Some((after, end)) = star {
            p = after;
            t = end + 1;
            star = Some((after, t));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

/// The patterns of a `--forge-go-only` value.
pub(super) fn patterns(value: &str) -> Vec<String> {
    value.split(',').map(str::trim).filter(|p| !p.is_empty()).map(String::from).collect()
}

/// What `forge go` passes on to the helper of each compile, and what its mark
/// covers.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Choice {
    pub env: Vec<(&'static str, OsString)>,
    /// Distinguishes the choices: empty for none.
    pub mark: String,
    pub notes: Vec<String>,
    /// For the report.
    pub text: Option<String>,
}

/// The choice `--forge-go-only` (`only`) and `FORGE_GO_PROFILE` (`profile`)
/// make. A profile that cannot be read leaves no function out.
pub(super) fn choose(only: &[String], profile: Option<&str>) -> Choice {
    let mut choice = Choice::default();
    if !only.is_empty() {
        let only = only.join(",");
        choice.mark = format!("only {only}");
        choice.text = Some(format!("the functions of --forge-go-only={only}"));
        choice.env.push((ONLY_ENV, only.into()));
        return choice;
    }
    let Some(profile) = profile.map(str::trim).filter(|p| !p.is_empty()) else { return choice };
    if profile == "off" {
        choice.mark = "profile off".into();
        choice.env.push((PROFILE_ENV, "off".into()));
        return choice;
    }
    let read = || -> Result<(PathBuf, String, usize), String> {
        let path = std::path::absolute(profile).map_err(|e| e.to_string())?;
        let (digest, hot) = load(&path)?;
        Ok((path, digest, hot.len()))
    };
    match read() {
        Ok((path, digest, hot)) => {
            choice.mark = format!("profile {digest}");
            choice.text = Some(format!("the {hot} hot functions of {}", path.display()));
            choice.env.push((PROFILE_ENV, path.into()));
            choice.env.push((DIGEST_ENV, digest.into()));
        }
        Err(e) => {
            choice.mark = "profile off".into();
            choice.env.push((PROFILE_ENV, "off".into()));
            choice.notes.push(format!("FORGE_GO_PROFILE={profile}: {e}: no function is left out for it"));
        }
    }
    choice
}

/// The choice as the helper finds it in its environment.
pub(crate) fn selection() -> Result<Selection, String> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(only) = var(ONLY_ENV) {
        return Ok(Selection::Only(patterns(&only.to_string_lossy())));
    }
    if let Some(path) = var(PROFILE_ENV) {
        if path == "off" {
            return Ok(Selection::All);
        }
        let (digest, hot) = load(Path::new(&path))?;
        // The mark in the cache key is of what `forge go` read.
        if var(DIGEST_ENV).is_none_or(|d| d != digest.as_str()) {
            return Err(format!("{} changed during the build", Path::new(&path).display()));
        }
        return Ok(Selection::Hot(hot));
    }
    // Go's own profile is in the go command's keys already. One that is
    // empty, or that this cannot read, leaves no function out.
    Ok(match var(PGO_ENV).map(|path| load(Path::new(&path))) {
        Some(Ok((_, hot))) => Selection::Hot(hot),
        _ => Selection::All,
    })
}

/// The digest of a profile and its hot functions.
fn load(path: &Path) -> Result<(String, HashSet<String>), String> {
    let size = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_PROFILE as u64 {
        return Err("too large a profile".into());
    }
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let weights = if data.starts_with(PREPROFILE) { edges(&data)? } else { samples(&data)? };
    let hot = hottest(weights);
    if hot.is_empty() {
        return Err("a profile without samples".into());
    }
    Ok((blake3::hash(&data).to_hex().to_string(), hot))
}

/// The heaviest functions, until they have [`HOT_PERCENT`] of the weight.
fn hottest(weights: HashMap<String, u64>) -> HashSet<String> {
    let total: u128 = weights.values().map(|&w| u128::from(w)).sum();
    let mut sorted: Vec<(String, u64)> = weights.into_iter().filter(|(_, w)| *w > 0).collect();
    sorted.sort_by(|(a, x), (b, y)| y.cmp(x).then_with(|| a.cmp(b)));
    let mut have = 0u128;
    let enough = |have: &u128| *have * 100 >= total * HOT_PERCENT;
    let hot = sorted.into_iter().take_while(|(_, w)| {
        let more = !enough(&have);
        have += u128::from(*w);
        more
    });
    hot.map(|(name, _)| unescape(&name)).collect()
}

/// Symbols have `%xx` for some characters of a package path.
fn unescape(name: &str) -> String {
    let mut out = Vec::new();
    let mut rest = name.as_bytes();
    while let Some((&c, tail)) = rest.split_first() {
        let hex = tail.get(..2).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        if let (b'%', Some(c)) = (c, hex) {
            out.push(c);
            rest = &tail[2..];
        } else {
            out.push(c);
            rest = tail;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| name.into())
}

/// The weight of the calls to each function, of the edges `go tool
/// preprofile` writes: three lines each, the caller, the callee, and the line
/// of the call with the weight.
fn edges(data: &[u8]) -> Result<HashMap<String, u64>, String> {
    let text = std::str::from_utf8(&data[PREPROFILE.len()..]).map_err(|_| "not a profile")?;
    let mut weights: HashMap<String, u64> = HashMap::new();
    let mut lines = text.lines();
    while let Some(_caller) = lines.next() {
        let (Some(callee), Some(call)) = (lines.next(), lines.next()) else { return Err("a truncated profile".into()) };
        let weight = call.split_once(' ').and_then(|(_, w)| w.parse::<u64>().ok()).ok_or("not a profile")?;
        let entry = weights.entry(callee.to_string()).or_default();
        *entry = entry.saturating_add(weight);
    }
    Ok(weights)
}

/// The fields of a protocol buffers message: their number and value.
struct Fields<'a>(&'a [u8]);

enum Field<'a> {
    Number(u64),
    Bytes(&'a [u8]),
}

fn varint(data: &mut &[u8]) -> Result<u64, String> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let (&b, rest) = data.split_first().ok_or("a truncated profile")?;
        *data = rest;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("not a profile".into())
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Field<'a>), String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let mut field = || -> Result<(u64, Field<'a>), String> {
            let key = varint(&mut self.0)?;
            let mut bytes = |n: usize| -> Result<&'a [u8], String> {
                let (head, rest) = self.0.split_at_checked(n).ok_or("a truncated profile")?;
                self.0 = rest;
                Ok(head)
            };
            let value = match key & 7 {
                1 => Field::Bytes(bytes(8)?),
                5 => Field::Bytes(bytes(4)?),
                2 => {
                    let n = varint(&mut self.0)?;
                    let (head, rest) = usize::try_from(n).ok().and_then(|n| self.0.split_at_checked(n)).ok_or("a truncated profile")?;
                    self.0 = rest;
                    Field::Bytes(head)
                }
                0 => Field::Number(varint(&mut self.0)?),
                _ => return Err("not a profile".into()),
            };
            Ok((key >> 3, value))
        };
        let field = field();
        if field.is_err() {
            self.0 = &[];
        }
        Some(field)
    }
}

/// Adds the numbers of a repeated field, packed or not.
fn numbers(field: &Field, out: &mut Vec<u64>) -> Result<(), String> {
    match *field {
        Field::Number(n) => out.push(n),
        Field::Bytes(mut bytes) => {
            while !bytes.is_empty() {
                out.push(varint(&mut bytes)?);
            }
        }
    }
    Ok(())
}

/// The numbers of fields `a` and `b` of a message: the last of each.
fn pair(message: &[u8], a: u64, b: u64) -> Result<(u64, u64), String> {
    let mut found = (0, 0);
    for field in Fields(message) {
        match field? {
            (n, Field::Number(v)) if n == a => found.0 = v,
            (n, Field::Number(v)) if n == b => found.1 = v,
            _ => {}
        }
    }
    Ok(found)
}

/// The time spent in each function itself, of a CPU profile (the message
/// `Profile` of `github.com/google/pprof/proto/profile.proto`, compressed or
/// not).
fn samples(data: &[u8]) -> Result<HashMap<String, u64>, String> {
    let unzipped;
    let data = if data.starts_with(&[0x1f, 0x8b]) {
        unzipped = gunzip(data)?;
        &unzipped[..]
    } else {
        data
    };
    let (mut types, mut stacks, mut strings) = (Vec::new(), Vec::new(), Vec::new());
    let (mut innermost, mut names) = (HashMap::new(), HashMap::new());
    for field in Fields(data) {
        match field? {
            (1, Field::Bytes(m)) => types.push(pair(m, 1, 2)?),
            (2, Field::Bytes(m)) => stacks.push(m),
            (4, Field::Bytes(m)) => {
                let (id, _) = pair(m, 1, 1)?;
                // The first line is of the innermost of the inlined functions.
                let line = Fields(m).filter_map(Result::ok).find_map(|f| if let (4, Field::Bytes(line)) = f { Some(line) } else { None });
                if let Some(line) = line {
                    innermost.insert(id, pair(line, 1, 1)?.0);
                }
            }
            (5, Field::Bytes(m)) => {
                let (id, name) = pair(m, 1, 2)?;
                names.insert(id, name);
            }
            (6, Field::Bytes(s)) => strings.push(s),
            _ => {}
        }
    }
    let string = |i: u64| usize::try_from(i).ok().and_then(|i| strings.get(i)).and_then(|s| std::str::from_utf8(s).ok()).unwrap_or("");
    let time = |&(kind, unit): &(u64, u64)| matches!((string(kind), string(unit)), ("samples", "count") | ("cpu", "nanoseconds"));
    let value = types.iter().position(time).ok_or("not a CPU profile")?;
    let mut weights: HashMap<String, u64> = HashMap::new();
    for stack in stacks {
        let (mut locations, mut values) = (Vec::new(), Vec::new());
        for field in Fields(stack) {
            match field? {
                (1, f) => numbers(&f, &mut locations)?,
                (2, f) => numbers(&f, &mut values)?,
                _ => {}
            }
        }
        let name = locations.first().and_then(|l| innermost.get(l)).and_then(|f| names.get(f)).map(|&n| string(n)).unwrap_or("");
        let weight = values.get(value).copied().unwrap_or(0);
        if !name.is_empty() && i64::try_from(weight).is_ok() {
            let entry = weights.entry(name.to_string()).or_default();
            *entry = entry.saturating_add(weight);
        }
    }
    Ok(weights)
}

/// The contents of a gzip file.
fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let bad = || "a damaged gzip file".to_string();
    let &[_, _, 8, flags, ..] = data else { return Err(bad()) };
    let mut rest = data.get(10..).ok_or_else(bad)?;
    let after = |rest: &[u8], n: usize| rest.len().checked_sub(n).map(|_| n);
    if flags & 4 != 0 {
        let n = usize::from(u16::from_le_bytes([*rest.first().ok_or_else(bad)?, *rest.get(1).ok_or_else(bad)?]));
        rest = &rest[after(rest, n + 2).ok_or_else(bad)?..];
    }
    // The name of the file, and a comment.
    for flag in [8, 16] {
        if flags & flag != 0 {
            let end = rest.iter().position(|&b| b == 0).ok_or_else(bad)?;
            rest = &rest[end + 1..];
        }
    }
    if flags & 2 != 0 {
        rest = &rest[after(rest, 2).ok_or_else(bad)?..];
    }
    let (body, tail) = rest.split_at(rest.len().checked_sub(8).ok_or_else(bad)?);
    let out = miniz_oxide::inflate::decompress_to_vec_with_limit(body, MAX_PROFILE).map_err(|_| bad())?;
    if tail[4..] != (out.len() as u32).to_le_bytes() {
        return Err(bad());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_name_functions_with_and_without_their_package() {
        let f = "example.com/m/kernels.SumU32";
        for p in ["example.com/m/kernels.SumU32", "kernels.SumU32", "SumU32", "Sum*", "*U32", "kernels.*", "*", "S*3*"] {
            assert!(names(p, f), "{p}");
        }
        for p in ["SumU3", "umU32", "m.SumU32", "kernels", "", "Sum*64", "sumu32"] {
            assert!(!names(p, f), "{p}");
        }
        assert!(names("(*T).M", "k.(*T).M"));
        assert_eq!(patterns(" A, k.B ,,"), ["A", "k.B"]);
        let only = Selection::Only(patterns("SumU32"));
        assert_eq!(only.leaves_out(f), None);
        assert_eq!(only.leaves_out("k.Dot"), Some("not among --forge-go-only"));
        assert_eq!(Selection::All.leaves_out(f), None);
    }

    #[test]
    fn hot_functions_have_99_percent_of_the_weight() {
        let weights = |list: &[(&str, u64)]| list.iter().map(|&(n, w)| (n.to_string(), w)).collect::<HashMap<_, _>>();
        let hot = hottest(weights(&[("k.A", 900), ("k.B", 80), ("k.C", 15), ("k.D", 4), ("k.E", 1), ("k.F", 0)]));
        // A, B and C have 99.5% together; without C it would be 98%.
        assert_eq!(hot, ["k.A", "k.B", "k.C"].map(String::from).into());
        // One function alone is hot, whatever its weight.
        assert_eq!(hottest(weights(&[("k.A", 1)])).len(), 1);
        assert!(hottest(weights(&[("k.A", 0)])).is_empty());
        assert_eq!(hottest(weights(&[("gopkg.in/yaml%2ev3.Sum", 5)])), ["gopkg.in/yaml.v3.Sum".to_string()].into());
    }

    #[test]
    fn the_edges_of_the_go_command_are_read() {
        let text = b"GO PREPROFILE V1\nmain.main\nk.Hot\n3 900\nmain.main\nk.Warm\n4 95\nk.Warm\nk.Cold\n1 5\n";
        let weights = edges(text).unwrap();
        assert_eq!(weights["k.Hot"], 900);
        let hot = hottest(weights);
        assert!(hot.contains("k.Hot") && hot.contains("k.Warm") && !hot.contains("k.Cold"));
        assert!(edges(b"GO PREPROFILE V1\nmain.main\nk.Hot\n").is_err());
        assert!(edges(b"GO PREPROFILE V1\nmain.main\nk.Hot\nx y\n").is_err());
    }

    /// A field of a message: a number, or bytes.
    fn number(n: u64, v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        for mut v in [n << 3, v] {
            while v >= 0x80 {
                out.push(v as u8 | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }
        out
    }

    fn message(n: u64, body: &[u8]) -> Vec<u8> {
        let mut out = number(n, body.len() as u64);
        out[0] |= 2;
        out.extend(body);
        out
    }

    /// A CPU profile: `k.Hot` inlined in `main.main` has 300 of 303 samples.
    fn cpu_profile() -> Vec<u8> {
        let mut out = Vec::new();
        for (kind, unit) in [(1, 2), (3, 4)] {
            out.extend(message(1, &[number(1, kind), number(2, unit)].concat()));
        }
        // Packed and not.
        out.extend(message(2, &[message(1, &[1, 2]), message(2, &[0xac, 0x02, 0x80, 0x01])].concat()));
        out.extend(message(2, &[number(1, 2), number(2, 2), number(2, 20)].concat()));
        out.extend(message(2, &[number(1, 3), number(2, 1), number(2, 10)].concat()));
        out.extend(message(4, &[number(1, 1), message(4, &number(1, 11)), message(4, &number(1, 12))].concat()));
        out.extend(message(4, &[number(1, 2), message(4, &number(1, 12))].concat()));
        out.extend(message(4, &[number(1, 3), message(4, &number(1, 13))].concat()));
        for (id, name) in [(11, 5), (12, 6), (13, 7)] {
            out.extend(message(5, &[number(1, id), number(2, name)].concat()));
        }
        for s in ["", "samples", "count", "cpu", "nanoseconds", "k.Hot", "main.main", "k.Cold"] {
            out.extend(message(6, s.as_bytes()));
        }
        out
    }

    fn gzip(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1f, 0x8b, 8, 8, 0, 0, 0, 0, 0, 255, b'c', b'p', b'u', 0];
        out.extend(miniz_oxide::deflate::compress_to_vec(data, 6));
        out.extend([0; 4]);
        out.extend((data.len() as u32).to_le_bytes());
        out
    }

    #[test]
    fn a_cpu_profile_weighs_the_innermost_function() {
        let profile = cpu_profile();
        for data in [profile.clone(), gzip(&profile)] {
            let weights = samples(&data).unwrap();
            assert_eq!((weights["k.Hot"], weights["main.main"], weights["k.Cold"]), (300, 2, 1));
        }
        assert_eq!(hottest(samples(&profile).unwrap()), ["k.Hot".to_string()].into());
    }

    #[test]
    fn what_is_no_cpu_profile_is_refused() {
        assert!(samples(b"hello").is_err());
        assert!(samples(b"").unwrap_err().contains("not a CPU profile"));
        let mut damaged = gzip(&cpu_profile());
        let last = damaged.len() - 1;
        damaged[last] ^= 1;
        assert!(samples(&damaged).unwrap_err().contains("gzip"));
        for cut in 0..cpu_profile().len() {
            // Any prefix ends in an answer.
            let _ = samples(&cpu_profile()[..cut]);
        }
        // Allocations are not time.
        let heap = [message(1, &[number(1, 1), number(2, 2)].concat()), message(6, b""), message(6, b"alloc_space"), message(6, b"bytes")].concat();
        assert!(samples(&heap).unwrap_err().contains("not a CPU profile"));
    }

    #[test]
    fn the_choice_names_what_it_depends_on() {
        assert_eq!(choose(&[], None), Choice::default());
        assert_eq!(choose(&[], Some(" ")), Choice::default());
        let off = choose(&[], Some("off"));
        assert_eq!((off.mark.as_str(), off.env), ("profile off", vec![(PROFILE_ENV, "off".into())]));
        let tmp = crate::private_tmp::PrivateDir::new("go-profile-test").unwrap();
        let path = tmp.path().join("cpu.pprof");
        let missing = choose(&[], path.to_str());
        assert_eq!(missing.notes.len(), 1);
        assert_eq!(missing.mark, "profile off");
        fs::write(&path, gzip(&cpu_profile())).unwrap();
        let first = choose(&[], path.to_str());
        assert!(first.notes.is_empty() && first.text.as_ref().unwrap().starts_with("the 1 hot functions of"), "{first:?}");
        // Another profile at the same path is another choice.
        fs::write(&path, cpu_profile()).unwrap();
        assert_ne!(choose(&[], path.to_str()).mark, first.mark);
        // The names given on the command line win.
        let only = choose(&patterns("A,B"), path.to_str());
        assert_eq!((only.mark.as_str(), only.env), ("only A,B", vec![(ONLY_ENV, "A,B".into())]));
    }
}
