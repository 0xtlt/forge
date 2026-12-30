//! Lists, response files and supplementary outputs shared by both Swift paths.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use super::{Plan, Unit, stays};
use crate::ir_front_end::{output, write_changed, write_object};

pub(super) type FileMap = BTreeMap<String, BTreeMap<String, String>>;

/// Deserializing straight into a BTreeMap silently replaces duplicate
/// sources or output kinds, losing the first requested destination.
/// Older Swift drivers (e.g. Xcode 16 / Swift 6.0) write the map in YAML,
/// while newer drivers write JSON.
pub(super) fn file_map(text: &str) -> Result<FileMap, String> {
    use serde::de::{Deserialize, Deserializer, Error, MapAccess, Visitor};
    use std::{fmt, marker::PhantomData};

    struct Unique<T>(BTreeMap<String, T>);
    impl<'de, T: Deserialize<'de>> Deserialize<'de> for Unique<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct Entries<T>(PhantomData<T>);
            impl<'de, T: Deserialize<'de>> Visitor<'de> for Entries<T> {
                type Value = Unique<T>;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a Swift output map")
                }

                fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Unique<T>, A::Error> {
                    let mut map = BTreeMap::new();
                    while let Some((key, value)) = entries.next_entry()? {
                        if map.insert(key, value).is_some() {
                            return Err(A::Error::custom("duplicate supplementary output"));
                        }
                    }
                    Ok(Unique(map))
                }
            }
            d.deserialize_map(Entries(PhantomData))
        }
    }

    if text.trim_start().starts_with('{') {
        let rows = serde_json::from_str::<Unique<Unique<String>>>(text).map_err(|e| format!("-supplementary-output-file-map: {e}"))?;
        return Ok(rows.0.into_iter().map(|(source, row)| (source, row.0)).collect());
    }
    yaml_file_map(text).map_err(|e| format!("-supplementary-output-file-map: {e}"))
}

fn yaml_file_map(text: &str) -> Result<FileMap, String> {
    let mut map: FileMap = BTreeMap::new();
    let mut current: Option<(String, Option<usize>)> = None;
    let mut saw_entry = false;
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" {
            continue;
        }
        if trimmed == "..." {
            break;
        }
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        if line.as_bytes().get(indent) == Some(&b'\t') {
            return Err(format!("tab indentation at line {line_no}"));
        }
        let content = &line[indent..];
        if indent == 0 {
            let (source, rest) = yaml_key_colon(content).map_err(|e| format!("{e} at line {line_no}"))?;
            let rest = strip_yaml_comment(rest).trim();
            if map.contains_key(&source) {
                return Err(format!("duplicate supplementary output at line {line_no}"));
            }
            map.insert(source.clone(), BTreeMap::new());
            saw_entry = true;
            if rest == "{}" {
                current = None;
            } else if rest.is_empty() {
                current = Some((source, None));
            } else {
                return Err(format!("expected a Swift output map at line {line_no}"));
            }
        } else {
            let Some((source, expected_indent)) = current.as_mut() else {
                return Err(format!("unexpected indented entry at line {line_no}"));
            };
            match expected_indent {
                Some(want) if *want != indent => return Err(format!("inconsistent indentation at line {line_no}")),
                None => *expected_indent = Some(indent),
                _ => {}
            }
            let (kind, rest) = yaml_key_colon(content).map_err(|e| format!("{e} at line {line_no}"))?;
            let value = yaml_scalar_value(rest).map_err(|e| format!("{e} at line {line_no}"))?;
            let row = map.get_mut(source).expect("current source inserted");
            if row.insert(kind, value).is_some() {
                return Err(format!("duplicate supplementary output at line {line_no}"));
            }
        }
    }
    if !saw_entry {
        return Err("expected a Swift output map".into());
    }
    Ok(map)
}

fn yaml_key_colon(s: &str) -> Result<(String, &str), String> {
    if s.starts_with('"') {
        let (key, rest) = yaml_double_quoted(s)?;
        let rest = rest.trim_start_matches([' ', '\t']);
        let after = rest.strip_prefix(':').ok_or("expected ':' after key")?;
        if !after.is_empty() && !after.starts_with([' ', '\t']) {
            return Err("expected whitespace or end of line after ':'".into());
        }
        return Ok((key, after));
    }
    if s.starts_with('\'') {
        let (key, rest) = yaml_single_quoted(s)?;
        let rest = rest.trim_start_matches([' ', '\t']);
        let after = rest.strip_prefix(':').ok_or("expected ':' after key")?;
        if !after.is_empty() && !after.starts_with([' ', '\t']) {
            return Err("expected whitespace or end of line after ':'".into());
        }
        return Ok((key, after));
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' && (i + 1 == bytes.len() || matches!(bytes[i + 1], b' ' | b'\t')) {
            let key = s[..i].trim_end_matches([' ', '\t']);
            if key.is_empty() {
                return Err("empty key".into());
            }
            return Ok((key.to_owned(), &s[i + 1..]));
        }
    }
    Err("expected ':' in mapping entry".into())
}

fn yaml_scalar_value(s: &str) -> Result<String, String> {
    let s = s.trim_start_matches([' ', '\t']);
    if s.is_empty() || s.starts_with('#') {
        return Err("missing supplementary output path".into());
    }
    if s.starts_with('"') {
        let (val, rest) = yaml_double_quoted(s)?;
        let rest = rest.trim_start_matches([' ', '\t']);
        if !rest.is_empty() && !rest.starts_with('#') {
            return Err("unexpected trailing content after quoted value".into());
        }
        return Ok(val);
    }
    if s.starts_with('\'') {
        let (val, rest) = yaml_single_quoted(s)?;
        let rest = rest.trim_start_matches([' ', '\t']);
        if !rest.is_empty() && !rest.starts_with('#') {
            return Err("unexpected trailing content after quoted value".into());
        }
        return Ok(val);
    }
    if s.starts_with(['{', '[']) {
        return Err("expected string value".into());
    }
    let val = strip_yaml_comment(s).trim_end_matches([' ', '\t']);
    if val.is_empty() {
        return Err("missing supplementary output path".into());
    }
    Ok(val.to_owned())
}

fn strip_yaml_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'#' && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t')) {
            return &s[..i];
        }
    }
    s
}

fn yaml_single_quoted(s: &str) -> Result<(String, &str), String> {
    let mut out = String::new();
    let mut chars = s[1..].char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if ch == '\'' {
            if chars.peek().is_some_and(|&(_, next)| next == '\'') {
                chars.next();
                out.push('\'');
            } else {
                return Ok((out, &s[1 + i + 1..]));
            }
        } else {
            out.push(ch);
        }
    }
    Err("unterminated single-quoted string".into())
}

fn yaml_double_quoted(s: &str) -> Result<(String, &str), String> {
    let mut out = String::new();
    let mut chars = s[1..].char_indices();
    let hex = |chars: &mut std::str::CharIndices<'_>, count: usize| -> Result<char, String> {
        let mut val = 0u32;
        for _ in 0..count {
            let (_, ch) = chars.next().ok_or("truncated escape sequence")?;
            let digit = ch.to_digit(16).ok_or("invalid hex escape")?;
            val = (val << 4) | digit;
        }
        char::from_u32(val).ok_or_else(|| "invalid unicode scalar".into())
    };
    while let Some((i, ch)) = chars.next() {
        match ch {
            '"' => return Ok((out, &s[1 + i + 1..])),
            '\\' => {
                let (_, esc) = chars.next().ok_or("unterminated escape sequence")?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '0' => out.push('\0'),
                    'a' => out.push('\u{0007}'),
                    'e' => out.push('\u{001B}'),
                    'v' => out.push('\u{000B}'),
                    ' ' => out.push(' '),
                    'x' => out.push(hex(&mut chars, 2)?),
                    'u' => out.push(hex(&mut chars, 4)?),
                    'U' => out.push(hex(&mut chars, 8)?),
                    _ => return Err(format!("unsupported escape \\{esc}")),
                }
            }
            _ => out.push(ch),
        }
    }
    Err("unterminated double-quoted string".into())
}

/// Map spellings and their single-output frontend options.
const OUTPUTS: &[(&str, &str)] = &[
    ("swiftmodule", "-emit-module-path"),
    ("swiftdoc", "-emit-module-doc-path"),
    ("swiftsourceinfo", "-emit-module-source-info-path"),
    ("dependencies", "-emit-dependencies-path"),
    ("swift-dependencies", "-emit-reference-dependencies-path"),
    ("diagnostics", "-serialize-diagnostics-path"),
    ("const-values", "-emit-const-values-path"),
    ("abi-baseline-json", "-emit-abi-descriptor-path"),
    ("objc-header", "-emit-objc-header-path"),
    ("swiftinterface", "-emit-module-interface-path"),
    ("private-swiftinterface", "-emit-private-module-interface-path"),
    ("package-swiftinterface", "-emit-package-module-interface-path"),
    ("tbd", "-emit-tbd-path"),
    ("swiftmodulesummary", "-emit-module-summary-path"),
];

pub(super) fn output_kind(kind: &str) -> Option<&'static str> {
    OUTPUTS.iter().find(|(k, _)| *k == kind).map(|(_, flag)| *flag)
}

pub(super) fn output_flag(arg: &str) -> bool {
    arg == "-emit-clang-header-path" || OUTPUTS.iter().any(|(_, flag)| *flag == arg)
}

/// Only swiftc should open a pipe or device. A preliminary read can
/// consume its entire input and leave the driver waiting for a writer.
pub(super) fn special(path: impl AsRef<Path>) -> bool {
    fs::metadata(path).is_ok_and(|meta| !meta.is_file() && !meta.is_dir())
}

pub(super) fn read_list(file: &str) -> io::Result<String> {
    if special(file) {
        return Err(io::Error::other("not a regular file"));
    }
    fs::read_to_string(file)
}

/// Options and nested response files belong to the driver. Only simple
/// source lists are independent of its own interpretation of each option.
pub(super) fn response_sources(arg: &str) -> Result<Vec<String>, String> {
    let invalid = || format!("the response file {arg}");
    let files = with_responses(vec![arg.to_owned()]).map_err(|_| invalid())?;
    if files.is_empty() || files.iter().any(|f| f.starts_with('-') || !f.ends_with(".swift")) {
        return Err(invalid());
    }
    Ok(files)
}

/// The arguments, with those of the response files (`@FILE`) in their place.
pub(super) fn with_responses(given: Vec<String>) -> Result<Vec<String>, String> {
    let mut args = Vec::with_capacity(given.len());
    for arg in given {
        if args.last().is_some_and(|prev| prev == "-Xlinker") {
            args.push(arg);
            continue;
        }
        let Some(file) = arg.strip_prefix('@') else {
            args.push(arg);
            continue;
        };
        let text = read_list(file).map_err(|e| format!("a response file in swiftc's plan ({file}): {e}"))?;
        let words = gnu_words(&text).ok_or_else(|| format!("the response file {file}"))?;
        if words.iter().any(|w| w.starts_with('@')) {
            return Err(format!("a response file in the response file {file}"));
        }
        args.extend(words);
    }
    Ok(args)
}

pub(super) use crate::ir_front_end::gnu_words;

/// An argument as a line of a response file.
pub(super) fn quoted(arg: &str) -> String {
    format!("\"{}\"\n", arg.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Keep long jobs below the spawn argument limit after expanding a
/// driver filelist. The standalone frontend needs its mode as argv[1].
pub(super) fn run_command(cmd: &mut Command, file: &Path) -> io::Result<Output> {
    if cmd.get_args().map(|arg| arg.len() + 1).sum::<usize>() <= 128 << 10 {
        return output(cmd);
    }
    let mut args = cmd.get_args().peekable();
    let mut short = Command::new(cmd.get_program());
    if let Some(frontend) = args.next_if(|a| *a == "-frontend") {
        short.arg(frontend);
    }
    let mut text = String::new();
    for arg in args {
        text.push_str(&quoted(arg.to_str().ok_or_else(|| io::Error::other("non-UTF-8 response argument"))?));
    }
    fs::write(file, text)?;
    output(short.arg(format!("@{}", file.display())))
}

/// Writes in the dependency file `path` the names `to` for the targets `from`.
pub(super) fn rename_targets(path: &Path, from: &[PathBuf], to: &[String]) -> io::Result<()> {
    let text = fs::read_to_string(path)?;
    let escaped = |name: &str| name.replace('\\', "\\\\").replace(' ', "\\ ").replace('$', "$$").replace('#', "\\#");
    let names: BTreeMap<String, String> = from.iter().zip(to).map(|(from, to)| (escaped(&from.to_string_lossy()), escaped(to))).collect();
    let mut renamed = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        match line.split_once(" : ").and_then(|(target, rest)| names.get(target).map(|name| (name, rest))) {
            Some((name, rest)) => {
                renamed.push_str(name);
                renamed.push_str(" : ");
                renamed.push_str(rest);
            }
            None => renamed.push_str(line),
        }
    }
    write_object(path, renamed.as_bytes())
}

/// Swift's temporary lists are valid only during discovery. For a single
/// primary (or WMO), each map entry has an equivalent frontend option.
/// Keep that option and its destination in the replayable command.
pub(super) fn expand(given: Vec<String>) -> Result<Vec<String>, String> {
    let args = with_responses(given)?;
    let mut result = Vec::new();
    let mut map = None;
    let mut primary = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let list = matches!(arg.as_str(), "-filelist" | "-primary-filelist" | "-output-filelist" | "-supplementary-output-file-map");
        if !list || result.last().is_some_and(|prev| prev == "-Xlinker") {
            result.push(arg);
            continue;
        }
        let file = args.next().ok_or_else(|| format!("{arg} without a file"))?;
        let text = read_list(&file).map_err(|e| format!("{arg} {file}: {e}"))?;
        match arg.as_str() {
            "-supplementary-output-file-map" if map.is_none() => {
                map = Some(file_map(&text)?);
            }
            "-filelist" if !text.is_empty() && text.lines().all(|s| !s.is_empty() && !s.starts_with(['-', '@'])) => {
                result.extend(text.lines().map(String::from));
            }
            "-primary-filelist" if primary.is_none() && text.lines().count() == 1 => primary = text.lines().next().map(String::from),
            "-output-filelist" if text.lines().count() == 1 => result.extend(["-o".into(), text.trim_end_matches(['\n', '\r']).into()]),
            _ => return Err(format!("unsupported {arg}")),
        }
    }
    if let Some(primary) = primary {
        let at = result.iter().position(|a| a == &primary).ok_or("primary missing from filelist")?;
        result.insert(at, "-primary-file".into());
    }
    if let Some(map) = map {
        let source = result
            .windows(2)
            .find(|a| a[0] == "-primary-file")
            .map(|a| &a[1])
            .or_else(|| result.iter().find(|a| a.ends_with(".swift")))
            .ok_or("no source for supplementary outputs")?;
        let row = map.get(source).filter(|_| map.len() == 1).ok_or("ambiguous supplementary output file map")?;
        let object = result.windows(2).find(|a| a[0] == "-o").map(|a| a[1].clone());
        for (kind, path) in row {
            // The driver can repeat the primary output in the map.
            if kind == "object" && object.as_ref() == Some(path) {
                continue;
            }
            let flag = output_kind(kind).ok_or_else(|| format!("unknown supplementary output {kind}"))?;
            result.extend([flag.into(), path.clone()]);
        }
    }
    Ok(result)
}

const DEPS: &str = "-emit-dependencies-path";

impl Unit {
    pub(super) fn follow(&mut self, job: Vec<String>, plan: &Plan) -> Result<(), String> {
        if job[0] != self.argv[0] || job.windows(2).find(|a| a[0] == "-target").map(|a| a[1].as_str()) != self.option("-target") {
            return Err("different frontends for a module".into());
        }
        if job[2] == "-emit-module" {
            if !self.after.is_empty() || !job.iter().any(|a| a == "-o") || plan.sources.iter().any(|s| !job.contains(s)) {
                return Err("unexpected module job".into());
            }
        } else if job.get(3).is_none_or(|file| !self.other_files().any(|(_, path)| path == file && path.ends_with(".swiftinterface"))) {
            return Err("an interface check without its producer".into());
        }
        self.after.push(job);
        Ok(())
    }

    fn other_files(&self) -> impl Iterator<Item = (&str, &str)> {
        std::iter::once(&self.argv)
            .chain(&self.after)
            .flat_map(|job| job.windows(2))
            .filter(|pair| output_flag(&pair[0]) || pair[0] == "-o")
            .map(|pair| (pair[0].as_str(), pair[1].as_str()))
    }

    pub(super) fn check_outputs(&self, plan: &Plan) -> Result<(), String> {
        let mut paths = std::collections::BTreeSet::from([self.planned.as_str()]);
        for job in std::iter::once(&self.argv).chain(&self.after) {
            let mut seen = std::collections::BTreeSet::new();
            for (i, flag) in job.iter().enumerate().skip(3) {
                if output_flag(flag) || flag == "-o" {
                    let path = job.get(i + 1).ok_or("missing supplementary output path")?;
                    if !seen.insert(flag)
                        || path.is_empty()
                        || path.starts_with('-')
                        || path.starts_with("/dev/")
                        || special(path)
                        || !paths.insert(path)
                        || plan.sources.contains(path)
                    {
                        return Err(format!("invalid or repeated supplementary output {flag} {path}"));
                    }
                } else if flag.starts_with("-emit-") || flag.starts_with("-serialize-diagnostics") || flag.starts_with("-index-") {
                    return Err(format!("unknown supplementary output {flag}"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn outputs(&self, object: &Path, by: &str) -> Vec<(String, PathBuf)> {
        let mut files = vec![(format!("swift-object-{by}"), object.into())];
        files.extend(self.other_files().enumerate().map(|(i, (_, path))| {
            let dest = if object != Path::new(&self.planned) && self.option(DEPS) == Some(path) { object.with_extension("d") } else { path.into() };
            (format!("swift-output-{i}"), dest)
        }));
        files
    }

    /// A link has a private object name even when its .d file is public.
    /// Keep a relocatable rule in the Store and bind it on both paths.
    pub(super) fn link_dependencies(&self, object: &Path) -> io::Result<()> {
        if let Some(dest) = self.option(DEPS) {
            let file = object.with_extension("d");
            rename_targets(&file, &[PathBuf::from(&self.planned)], &[object.to_string_lossy().into_owned()])?;
            write_object(Path::new(dest), &fs::read(file)?)?;
        }
        Ok(())
    }

    /// Stage every output in this invocation's private directory. An earlier
    /// build's file must never fill a hole in a successful but incomplete job.
    fn staged(&self, dir: &Path) -> Vec<PathBuf> {
        self.other_files().enumerate().map(|(i, (_, path))| dir.join(format!("aux-{i}")).join(Path::new(path).file_name().unwrap_or_default())).collect()
    }

    pub(super) fn run(&self, emit: &str, out: &Path, deps: &Path) -> io::Result<Output> {
        let dir = out.parent().unwrap();
        let paths = self.staged(dir);
        // ELF also records the object name as a file symbol. Keep it
        // independent of the private directory, as for WMO below.
        if !self.linux() && paths.is_empty() && self.after.is_empty() && self.option("-primary-file").is_some() {
            return run_command(&mut self.command(emit, out, deps), &out.with_extension("rsp"));
        }
        let mut paths = paths.iter();
        let mut written = BTreeMap::new();
        let mut result: Option<Output> = None;
        for (index, job) in std::iter::once(&self.argv).chain(&self.after).enumerate() {
            let mut cmd = Command::new(&job[0]);
            cmd.arg("-frontend").arg(if index == 0 { emit } else { &job[2] });
            for i in 3..job.len() {
                let value = &job[i];
                let flag = &job[i - 1];
                if output_flag(flag) || flag == "-o" {
                    let path = paths.next().ok_or_else(|| io::Error::other("missing output"))?;
                    fs::create_dir_all(path.parent().unwrap())?;
                    cmd.arg(path);
                    written.insert(value, path);
                } else if i == 3 && job[2] == "-typecheck-module-from-interface" {
                    cmd.arg(written.get(value).ok_or_else(|| io::Error::other("missing interface"))?);
                } else {
                    cmd.arg(value);
                }
            }
            if index == 0 {
                if self.option(DEPS).is_none() {
                    cmd.arg(DEPS).arg(deps);
                }
                // Swift hashes the primary output path into __swift_modhash
                // and records it in emitted IR. Use a stable name while
                // keeping each invocation's actual files private.
                cmd.args(["-o", "-"]);
            } else if job[2] == "-emit-module" && !job.iter().any(|s| s == DEPS) {
                cmd.arg(DEPS).arg(dir.join("module.d"));
            }
            let mut ran = run_command(&mut cmd, &out.with_extension("rsp"))?;
            if !ran.status.success() {
                return Ok(ran);
            }
            if index == 0 {
                fs::write(out, std::mem::take(&mut ran.stdout))?;
            }
            if let Some(first) = &mut result {
                first.stdout.append(&mut ran.stdout);
                first.stderr.append(&mut ran.stderr);
            } else {
                result = Some(ran);
            }
        }
        Ok(result.unwrap())
    }

    pub(super) fn depfiles(&self, dir: &Path, own: PathBuf) -> Vec<PathBuf> {
        let mut files = Vec::new();
        if self.option(DEPS).is_none() {
            files.push(own);
        }
        if self.after.iter().any(|job| job[2] == "-emit-module" && !job.iter().any(|s| s == DEPS)) {
            files.push(dir.join("module.d"));
        }
        files.extend(self.other_files().zip(self.staged(dir)).filter_map(|((flag, _), path)| (flag == DEPS).then_some(path)));
        files
    }

    /// Swift names its actual outputs in Make rules, including the IR path.
    /// Rewrite targets only, never prerequisites or substrings of other names.
    pub(super) fn publish(&self, out: &Path, object: &Path) -> io::Result<Vec<Vec<u8>>> {
        let mut paths = self.staged(out.parent().unwrap());
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        paths.push(PathBuf::from("-"));
        let mut names: Vec<_> = self.other_files().map(|(_, p)| p.to_owned()).collect();
        names.push(self.planned.clone());
        let mut files = Vec::new();
        for ((flag, _), path) in self.other_files().zip(&paths) {
            if flag == DEPS {
                rename_targets(path, &paths, &names)?;
            }
            files.push(fs::read(path)?);
        }
        for ((_, dest), bytes) in self.outputs(object, "").into_iter().skip(1).zip(&files) {
            if stays(&dest) { write_changed(&dest, bytes) } else { write_object(&dest, bytes) }?;
        }
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    #[test]
    fn primary_filelists_and_maps_are_bound_to_one_output() {
        let dir = PrivateDir::new("swift-lists").unwrap();
        let file = |name: &str, data: &str| {
            let path = dir.path().join(name);
            fs::write(&path, data).unwrap();
            path.to_str().unwrap().to_string()
        };
        let sources = file("source files", "one.swift\ntwo words.swift\n");
        let primary = file("primary", "two words.swift\n");
        let outputs = file("out", "two.o\n");
        let read = |map: &str| {
            let map = file("map", map);
            let flags = [
                "-frontend", "-c", "-filelist", &sources, "-primary-filelist", &primary,
                "-output-filelist", &outputs, "-supplementary-output-file-map", &map,
            ];
            let rsp = file("response", &flags.into_iter().map(quoted).collect::<String>());
            expand(vec!["swift-frontend".into(), format!("@{rsp}")])
        };
        let args = read(r#"{"two words.swift":{"object":"two.o","dependencies":"two.d","diagnostics":"two.dia"}}"#).unwrap();
        assert_eq!(
            args,
            [
                "swift-frontend",
                "-frontend",
                "-c",
                "one.swift",
                "-primary-file",
                "two words.swift",
                "-o",
                "two.o",
                "-emit-dependencies-path",
                "two.d",
                "-serialize-diagnostics-path",
                "two.dia"
            ]
        );
        for bad in [
            "{",
            "{}",
            r#"{"one.swift":{}}"#,
            r#"{"two words.swift":{"future":"a"}}"#,
            r#"{"two words.swift":{"diagnostics":"first","diagnostics":"second"}}"#,
            r#"{"two words.swift":{"diagnostics":"first"},"two words.swift":{}}"#,
            r#"{"two words.swift":{"object":"another.o"}}"#,
            r#"{"two words.swift":{},"one.swift":{}}"#,
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
        // Xcode 16 / Swift 6.0 drivers write YAML output maps.
        let yaml_args = read("\"two words.swift\":\n  object: \"two.o\"\n  dependencies: \"two.d\"\n  diagnostics: two.dia\n").unwrap();
        assert_eq!(yaml_args, args);
        let parsed = file_map(
            "---\n\"\":\n  swiftmodule: \"/tmp/two words/M.swiftmodule\"\n\"a\\\"b.swift\":\n  dependencies: '/tmp/it''s.d'\n\"empty.swift\": {}\n...\n",
        )
        .unwrap();
        assert_eq!(parsed[""]["swiftmodule"], "/tmp/two words/M.swiftmodule");
        assert_eq!(parsed["a\"b.swift"]["dependencies"], "/tmp/it's.d");
        assert!(parsed["empty.swift"].is_empty());
        for bad_yaml in [
            "",
            "\"main.swift\"",
            "\"main.swift\":\n  diagnostics: \"first\"\n  diagnostics: \"second\"\n",
            "\"main.swift\":\n  diagnostics: \"first\"\n\"main.swift\": {}\n",
            "  dependencies: \"a.d\"\n",
            "\"main.swift\":\n  dependencies:\n",
        ] {
            assert!(file_map(bad_yaml).is_err(), "{bad_yaml}");
        }
    }
}
