//! Shared utilities: glob matching, `cfg(...)` parsing, binary codecs, path/env helpers, and option expansion.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Component, Path, PathBuf};

use crate::store::FileIdentity;

// ------------------------------------------------------------------ Globs

fn match_class(mut rest: &[u8], c: u8, caret_negates: bool, git_syntax: bool) -> Option<(bool, &[u8])> {
    let negated = match rest.first() {
        Some(b'!') => { rest = &rest[1..]; true }
        Some(b'^') if caret_negates => { rest = &rest[1..]; true }
        _ => false,
    };
    let (mut prev, mut found, mut first) = (0u8, false, true);
    loop {
        let (&one, after) = rest.split_first()?;
        if !git_syntax && one == b']' && !first {
            return Some((found != negated, after));
        }
        rest = after;
        first = false;
        match one {
            b'\\' if git_syntax => {
                let (&lit, after) = rest.split_first()?;
                rest = after;
                found |= lit == c;
                prev = lit;
            }
            b'-' if git_syntax && prev != 0 && rest.first().is_some_and(|&b| b != b']') => {
                let (&f, after) = rest.split_first().unwrap();
                let (end, after) = if f == b'\\' { after.split_first().map(|(&e, a)| (e, a))? } else { (f, after) };
                rest = after;
                found |= prev <= c && c <= end;
                prev = 0;
            }
            b'[' if git_syntax && rest.first() == Some(&b':') => {
                let scan = &rest[1..];
                let close = scan.iter().position(|&b| b == b']')?;
                if let Some(name) = scan[..close].strip_suffix(b":") {
                    rest = &scan[close + 1..];
                    found |= named_class(name, c)?;
                    prev = 0;
                } else {
                    found |= c == b'[';
                    prev = b'[';
                }
            }
            lo if !git_syntax && rest.first() == Some(&b'-') && rest.get(1).is_some_and(|&hi| hi != b']') => {
                found |= lo <= c && c <= rest[1];
                rest = &rest[2..];
            }
            _ => {
                found |= one == c;
                prev = one;
            }
        }
        if git_syntax {
            match rest.first() {
                Some(b']') => return Some((found != negated, &rest[1..])),
                Some(_) => {}
                None => return None,
            }
        }
    }
}

fn named_class(name: &[u8], c: u8) -> Option<bool> {
    Some(match name {
        b"alnum" => c.is_ascii_alphanumeric(),
        b"alpha" => c.is_ascii_alphabetic(),
        b"blank" => c == b' ' || c == b'\t',
        b"cntrl" => c.is_ascii_control(),
        b"digit" => c.is_ascii_digit(),
        b"graph" => c.is_ascii_graphic(),
        b"lower" => c.is_ascii_lowercase(),
        b"print" => c.is_ascii_graphic() || c == b' ',
        b"punct" => c.is_ascii_punctuation(),
        b"space" => matches!(c, b' ' | b'\t' | b'\n' | b'\r'),
        b"upper" => c.is_ascii_uppercase(),
        b"xdigit" => c.is_ascii_hexdigit(),
        _ => return None,
    })
}

/// Linear-space component glob (`*`, `?`, `[...]`); unclosed `[` matches literally.
pub fn glob_component(pattern: &[u8], name: &[u8], caret_negates: bool) -> bool {
    let (mut p, mut n, mut star) = (0, 0, None);
    loop {
        let next = match pattern.get(p) {
            None if n == name.len() => return true,
            None => None,
            Some(b'*') => { p += 1; star = Some((p, n)); continue; }
            Some(b'?') => (n < name.len()).then_some(p + 1),
            Some(b'[') => name.get(n).and_then(|&c| match match_class(&pattern[p + 1..], c, caret_negates, false) {
                Some((true, rest)) => Some(pattern.len() - rest.len()),
                Some((false, _)) => None,
                None => (c == b'[').then_some(p + 1),
            }),
            Some(&c) => (name.get(n) == Some(&c)).then_some(p + 1),
        };
        match (next, star) {
            (Some(np), _) => { p = np; n += 1; }
            (None, Some((sp, sn))) if sn < name.len() => { star = Some((sp, sn + 1)); (p, n) = (sp, sn + 1); }
            _ => return false,
        }
    }
}

enum FailedMemo {
    Flat { bits: Vec<bool>, stride: usize },
    Sparse(HashSet<(usize, usize)>),
}

impl FailedMemo {
    fn new(pat_len: usize, text_len: usize) -> Self {
        let stride = text_len + 1;
        match pat_len.checked_add(1).and_then(|p| p.checked_mul(stride)) {
            Some(cells) if cells <= 65_536 => Self::Flat { bits: vec![false; cells], stride },
            _ => Self::Sparse(HashSet::new()),
        }
    }
    fn contains(&self, p: usize, t: usize) -> bool {
        match self { Self::Flat { bits, stride } => bits[p * stride + t], Self::Sparse(set) => set.contains(&(p, t)) }
    }
    fn insert(&mut self, p: usize, t: usize) {
        match self { Self::Flat { bits, stride } => bits[p * *stride + t] = true, Self::Sparse(set) => { set.insert((p, t)); } }
    }
}

fn collapse_stars(pattern: &[u8]) -> Cow<'_, [u8]> {
    let (mut out, mut i): (Option<Vec<u8>>, usize) = (None, 0);
    while i < pattern.len() {
        if pattern[i] == b'\\' {
            if let Some(out) = &mut out { out.extend_from_slice(&pattern[i..(i + 2).min(pattern.len())]); }
            i += 2;
            continue;
        }
        if pattern[i] != b'*' {
            if let Some(out) = &mut out { out.push(pattern[i]); }
            i += 1;
            continue;
        }
        let start = i;
        while i < pattern.len() && pattern[i] == b'*' { i += 1; }
        let component = (start == 0 || pattern[start - 1] == b'/') && (i == pattern.len() || pattern[i] == b'/');
        let kept = if component { (i - start).min(2) } else { 1 };
        if kept == i - start {
            if let Some(out) = &mut out { out.extend_from_slice(&pattern[start..i]); }
        } else {
            out.get_or_insert_with(|| pattern[..start].to_vec()).extend(std::iter::repeat_n(b'*', kept));
        }
    }
    out.map_or(Cow::Borrowed(pattern), Cow::Owned)
}

fn has_multiple_wildcard_runs(pattern: &[u8]) -> bool {
    let (mut runs, mut prev_star, mut i) = (0u8, false, 0);
    while i < pattern.len() {
        if pattern[i] == b'\\' { prev_star = false; i += 2; continue; }
        if pattern[i] == b'*' {
            if !prev_star {
                runs += 1;
                if runs >= 2 { return true; }
                prev_star = true;
            }
        } else {
            prev_star = false;
        }
        i += 1;
    }
    false
}

fn glob_git_step(pattern: &[u8], text: &[u8], mut failed: Option<&mut FailedMemo>) -> bool {
    if failed.as_ref().is_some_and(|m| m.contains(pattern.len(), text.len())) {
        return false;
    }
    let matched = match pattern {
        [] => text.is_empty(),
        [b'*', b'*', b'/', rest @ ..] => {
            glob_git_step(rest, text, failed.as_deref_mut())
                || text.iter().enumerate().any(|(i, &c)| c == b'/' && glob_git_step(rest, &text[i + 1..], failed.as_deref_mut()))
        }
        [b'*', b'*', rest @ ..] => (0..=text.len()).any(|i| glob_git_step(rest, &text[i..], failed.as_deref_mut())),
        [b'*', rest @ ..] => (0..=text.len()).take_while(|&i| i == 0 || text[i - 1] != b'/').any(|i| glob_git_step(rest, &text[i..], failed.as_deref_mut())),
        [b'?', rest @ ..] => text.first().is_some_and(|&c| c != b'/') && glob_git_step(rest, &text[1..], failed.as_deref_mut()),
        [b'[', rest @ ..] => text.split_first().is_some_and(|(&c, rest_text)| {
            match_class(rest, c, true, true).is_some_and(|(found, after)| found && c != b'/' && glob_git_step(after, rest_text, failed.as_deref_mut()))
        }),
        [b'\\', literal, rest @ ..] | [literal, rest @ ..] => text.first() == Some(literal) && glob_git_step(rest, &text[1..], failed.as_deref_mut()),
    };
    if !matched && let Some(m) = failed { m.insert(pattern.len(), text.len()); }
    matched
}

/// `.gitignore`-style wildmatch supporting `?`, `*`, `**`, `[...]`, `\`, and `[:name:]`.
pub fn glob_git(pattern: &[u8], text: &[u8]) -> bool {
    let pattern = collapse_stars(pattern);
    let pattern = pattern.as_ref();
    if !has_multiple_wildcard_runs(pattern) {
        return glob_git_step(pattern, text, None);
    }
    let mut failed = FailedMemo::new(pattern.len(), text.len());
    glob_git_step(pattern, text, Some(&mut failed))
}

// ------------------------------------------------------------- cfg(...)

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cfg {
    Atom(String),
    KeyValue(String, String),
    All(Vec<Cfg>),
    Any(Vec<Cfg>),
    Not(Box<Cfg>),
}

impl Cfg {
    pub fn eval(&self, atom: &dyn Fn(&str, Option<&str>) -> bool) -> bool {
        match self {
            Cfg::Atom(n) => atom(n, None),
            Cfg::KeyValue(k, v) => atom(k, Some(v)),
            Cfg::All(cs) => cs.iter().all(|c| c.eval(atom)),
            Cfg::Any(cs) => cs.iter().any(|c| c.eval(atom)),
            Cfg::Not(c) => !c.eval(atom),
        }
    }
}

pub fn parse_cfg(text: &str) -> Option<Cfg> {
    struct Parser<'a> { s: &'a str }
    impl<'a> Parser<'a> {
        fn ws(&mut self) { self.s = self.s.trim_start(); }
        fn eat(&mut self, c: char) -> bool {
            self.ws();
            self.s.strip_prefix(c).is_some_and(|rest| { self.s = rest; true })
        }
        fn ident(&mut self) -> Option<&'a str> {
            self.ws();
            let end = self.s.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-')).unwrap_or(self.s.len());
            let (name, rest) = self.s.split_at(end);
            (!name.is_empty()).then(|| { self.s = rest; name })
        }
        fn expr(&mut self) -> Option<Cfg> {
            let name = self.ident()?;
            if self.eat('(') {
                let mut list = Vec::new();
                while !self.eat(')') {
                    list.push(self.expr()?);
                    if !self.eat(',') {
                        if self.eat(')') { break; }
                        return None;
                    }
                }
                return match name {
                    "all" => Some(Cfg::All(list)),
                    "any" => Some(Cfg::Any(list)),
                    "not" if list.len() == 1 => Some(Cfg::Not(Box::new(list.pop().unwrap()))),
                    _ => None,
                };
            }
            if self.eat('=') {
                self.ws();
                let (val, rest) = self.s.strip_prefix('"')?.split_once('"')?;
                self.s = rest;
                return Some(Cfg::KeyValue(name.to_string(), val.to_string()));
            }
            Some(Cfg::Atom(name.to_string()))
        }
    }
    let mut p = Parser { s: text };
    let cfg = p.expr()?;
    p.ws();
    p.s.is_empty().then_some(cfg)
}

// ------------------------------------------ Binary FileIdentity/OsStr codec

pub fn os_str_bytes(s: &OsStr) -> Option<&[u8]> {
    #[cfg(unix)]
    { Some(s.as_bytes()) }
    #[cfg(not(unix))]
    { s.to_str().map(str::as_bytes) }
}

pub fn decode_os_bytes(raw: &[u8]) -> Option<OsString> {
    #[cfg(unix)]
    { Some(OsString::from_vec(raw.to_vec())) }
    #[cfg(not(unix))]
    { std::str::from_utf8(raw).ok().map(OsString::from) }
}

pub fn encode_len_bytes(raw: &[u8], out: &mut Vec<u8>) -> Option<()> {
    out.extend_from_slice(&u32::try_from(raw.len()).ok()?.to_le_bytes());
    out.extend_from_slice(raw);
    Some(())
}

pub fn encode_file_identity(id: &FileIdentity, out: &mut Vec<u8>) {
    out.extend_from_slice(&id.dev.to_le_bytes());
    out.extend_from_slice(&id.ino.to_le_bytes());
    out.extend_from_slice(&id.len.to_le_bytes());
    for v in [id.mtime, id.mtime_nsec, id.ctime, id.ctime_nsec] {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0 } }
    pub fn is_eof(&self) -> bool { self.pos == self.buf.len() }
    pub fn peek_u8(&self) -> Option<u8> { self.buf.get(self.pos).copied() }
    pub fn take_exact(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
    pub fn take_u8(&mut self) -> Option<u8> { Some(self.take_exact(1)?[0]) }
    pub fn take_u16(&mut self) -> Option<u16> { Some(u16::from_le_bytes(self.take_exact(2)?.try_into().ok()?)) }
    pub fn take_u32(&mut self) -> Option<u32> { Some(u32::from_le_bytes(self.take_exact(4)?.try_into().ok()?)) }
    pub fn take_u64(&mut self) -> Option<u64> { Some(u64::from_le_bytes(self.take_exact(8)?.try_into().ok()?)) }
    pub fn take_i64(&mut self) -> Option<i64> { Some(i64::from_le_bytes(self.take_exact(8)?.try_into().ok()?)) }
    pub fn take_u128(&mut self) -> Option<u128> { Some(u128::from_le_bytes(self.take_exact(16)?.try_into().ok()?)) }
    pub fn take_32(&mut self) -> Option<[u8; 32]> { self.take_exact(32)?.try_into().ok() }
    pub fn take_bytes(&mut self) -> Option<&'a [u8]> { let n = self.take_u32()? as usize; self.take_exact(n) }
    pub fn take_string(&mut self) -> Option<String> { std::str::from_utf8(self.take_bytes()?).ok().map(str::to_owned) }
    pub fn take_path(&mut self) -> Option<PathBuf> { decode_os_bytes(self.take_bytes()?).map(PathBuf::from) }
    pub fn take_identity(&mut self) -> Option<FileIdentity> {
        Some(FileIdentity {
            dev: self.take_u64()?, ino: self.take_u128()?, len: self.take_u64()?,
            mtime: self.take_i64()?, mtime_nsec: self.take_i64()?, ctime: self.take_i64()?, ctime_nsec: self.take_i64()?,
        })
    }
}

// --------------------------------------------------- Small shared helpers

pub fn cargo_home_with(cwd: Option<&Path>, env: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if let Some(p) = env("CARGO_HOME").filter(|p| !p.is_empty()) {
        return Some(match cwd { Some(base) => base.join(p), None => PathBuf::from(p) });
    }
    std::env::home_dir().map(|h| h.join(".cargo"))
}

pub fn cargo_home(cwd: Option<&Path>) -> Option<PathBuf> { cargo_home_with(cwd, |k| std::env::var_os(k)) }

/// Collapses `.` and `..` without resolving symlinks.
pub fn normalized_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => drop(out.pop()),
            part => out.push(part),
        }
    }
    out
}

pub fn is_hex16(s: &str) -> bool { s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()) }

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max { s.to_string() } else { s.chars().take(max.saturating_sub(1)).chain(['…']).collect() }
}

pub fn extern_crate_name(spec: &str) -> &str { spec.rsplit(':').next().unwrap_or(spec) }

#[cfg(unix)]
pub fn is_system_lib_path(canon: &Path, include_macos_system: bool) -> bool {
    let s = canon.to_string_lossy();
    let trimmed = s.trim_end_matches('/');
    matches!(trimmed, "/lib" | "/lib64" | "/usr/lib" | "/usr/lib64")
        || (include_macos_system && trimmed.starts_with("/System/Library/"))
        || trimmed.strip_prefix("/usr/lib/").or_else(|| trimmed.strip_prefix("/lib/")).is_some_and(|sub| !sub.contains('/') && sub.contains("-linux-"))
}

/// Expands clustered short options (e.g. `-qrj4` -> `-q -r -j 4`), stopping at `--`.
pub fn expand_short_options(args: &[String], flags: &[char], values: &[char]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut rest = args;
    while let Some((arg, tail)) = rest.split_first() {
        rest = tail;
        if arg == "--" {
            out.push(arg.clone());
            out.extend(tail.iter().cloned());
            break;
        }
        let Some(cluster) = arg.strip_prefix('-').filter(|c| !c.is_empty() && !arg.starts_with("--")) else {
            out.push(arg.clone());
            continue;
        };
        let chars: Vec<char> = cluster.chars().collect();
        let (mut known, mut parts) = (chars.len() > 1 && flags.contains(&chars[0]), Vec::new());
        for (k, &c) in chars.iter().enumerate() {
            if flags.contains(&c) {
                parts.push(format!("-{c}"));
            } else if values.contains(&c) {
                parts.push(format!("-{c}"));
                let tail_str: String = chars[k + 1..].iter().collect();
                let value = tail_str.strip_prefix('=').unwrap_or(&tail_str);
                if !value.is_empty() || tail_str.starts_with('=') {
                    parts.push(value.to_string());
                }
                break;
            } else {
                known = false;
                break;
            }
        }
        if known { out.extend(parts); } else { out.push(arg.clone()); }
    }
    out
}
