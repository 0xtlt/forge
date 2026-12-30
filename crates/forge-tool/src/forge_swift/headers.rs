//! Headers the key of an object needs and the frontend's dependency file
//! leaves out: those of a `[system]` module, those a header marks itself, and
//! the ones of the host's own directories.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use super::MAX_HEADERS;
use crate::hash::Hasher;

/// Where Clang looks for the headers of Linux when no sysroot replaces `/`.
const HOST: &[&str] = &["/usr/local/include", "/include", "/usr/include", TARGETS];
/// Those of the targets of GCC, which [`present`] finds.
const TARGETS: &str = "/usr/*/include";
/// Where it finds the GCC whose C++ library it takes.
const HOST_CXX: &[&str] = &["/usr/lib/gcc", "/usr/lib/gcc-cross", "/usr/lib64/gcc", "/opt/rh"];
/// Where a GCC can be next to a compiler, from its prefix.
const GCC: &[&str] = &["lib/gcc", "lib/gcc-cross", "lib64/gcc"];

pub(super) fn host(cxx: bool) -> Vec<PathBuf> {
    HOST.iter().chain(if cxx { HOST_CXX } else { &[] }).map(PathBuf::from).collect()
}

/// The directories of the host Clang can still read with a sysroot: when that
/// has no GCC, it takes the one next to itself, which is the host's for a
/// Swift in `/usr`. One that is only next to another Swift is not known.
pub(super) fn beside(frontend: &Path, cxx: bool) -> Result<Vec<PathBuf>, String> {
    let real = frontend.canonicalize().map_err(|e| format!("{}: {e}", frontend.display()))?;
    match real.ancestors().nth(2) {
        Some(prefix) if prefix == Path::new("/usr") => Ok(if cxx { host(true) } else { vec![TARGETS.into()] }),
        Some(prefix) if GCC.iter().any(|gcc| prefix.join(gcc).exists()) => {
            Err(format!("the headers of the GCC in {} are not in the key", prefix.display()))
        }
        _ => Ok(Vec::new()),
    }
}

/// The directories of `host` as they are now, with those of the targets in
/// place of [`TARGETS`]. The GCC of a target can have a C library of its own
/// in `/usr/TRIPLE/include`, like the cross compilers of Debian. Clang looks
/// there before `/usr/include`, but only if it finds that GCC: with one such
/// directory, the installations of GCC are in the list too.
pub(super) fn present(host: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut dirs = Vec::new();
    for dir in host {
        let Some(usr) = dir.parent().filter(|all| all.ends_with("*")).and_then(Path::parent) else {
            dirs.push(dir.clone());
            continue;
        };
        let entries = match fs::read_dir(usr) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            entries => entries.and_then(|entries| entries.map(|e| Ok(e?.path())).collect::<io::Result<Vec<_>>>()),
        };
        let mut targets = entries.map_err(|e| format!("{}: {e}", usr.display()))?;
        targets.retain(|path| path.file_name().is_some_and(|name| name.to_string_lossy().contains("linux")));
        targets.iter_mut().for_each(|path| path.push("include"));
        targets.retain(|path| path.exists());
        if !targets.is_empty() {
            targets.extend(GCC.iter().map(|gcc| usr.join(gcc)));
        }
        targets.sort_unstable();
        dirs.extend(targets);
    }
    let mut seen = std::collections::BTreeSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    Ok(dirs)
}

/// What tells settled versions of a file apart without reading it.
#[cfg(unix)]
pub(super) type Stamp = (u64, u64, i64, i64, i64, i64);
#[cfg(not(unix))]
pub(super) type Stamp = (u64, Option<SystemTime>);

#[cfg(unix)]
fn stamp_of(m: &fs::Metadata) -> Stamp {
    use std::os::unix::fs::MetadataExt as _;
    (m.ino(), m.size(), m.mtime(), m.mtime_nsec(), m.ctime(), m.ctime_nsec())
}

#[cfg(not(unix))]
fn stamp_of(m: &fs::Metadata) -> Stamp {
    (m.len(), m.modified().ok())
}

#[cfg(unix)]
pub(super) fn stamp(path: &Path) -> Option<Stamp> {
    fs::metadata(path).ok().map(|m| stamp_of(&m))
}

/// Two writes in one clock tick can leave the same stamp. Include the
/// contents until the stamp alone can distinguish a later write.
fn key_entry(h: &mut Hasher, path: &Path, meta: Option<&fs::Metadata>, at: SystemTime) -> io::Result<()> {
    h.field(path.as_os_str().as_encoded_bytes());
    let stamp = meta.map(stamp_of);
    if let Some(m) = meta
        && m.is_file()
        && !crate::store::settled(m, at)
    {
        use std::io::Read as _;
        let file = crate::store::open_regular(&path.canonicalize()?)?;
        let mut digest = blake3::Hasher::new();
        digest.update_reader(file.take(m.len().saturating_add(1)))?;
        if digest.count() != m.len() {
            return Err(io::Error::other("header changed size while reading"));
        }
        h.field(format!("{stamp:?}:{}", digest.finalize()));
    } else {
        h.field(format!("{stamp:?}"));
    }
    Ok(())
}

/// Key every entry in `dir`, following links, or record that the directory
/// is absent. Judge all stamps at the start of the walk.
pub(super) fn key_tree(h: &mut Hasher, dir: &Path, count: &mut usize) -> Result<(), String> {
    let at = SystemTime::now();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(path) = todo.pop() {
        *count += 1;
        if *count > MAX_HEADERS {
            return Err(format!("more than {MAX_HEADERS} files"));
        }
        let fail = |e| format!("{}: {e}", path.display());
        let meta = match fs::metadata(&path) {
            Ok(m) => Some(m),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(fail(e)),
        };
        key_entry(h, &path, meta.as_ref(), at).map_err(fail)?;
        if meta.is_some_and(|m| m.is_dir()) {
            let entries = fs::read_dir(&path).and_then(|entries| entries.map(|e| Ok(e?.path())).collect::<io::Result<Vec<_>>>());
            let mut entries = entries.map_err(fail)?;
            entries.sort_unstable();
            todo.extend(entries);
        }
    }
    Ok(())
}

/// Whether a file starts as none that C can include without an error does: an
/// object, an archive, a module or what else a compiler writes.
#[cfg(unix)]
pub(super) fn is_binary(bytes: &[u8]) -> bool {
    const STARTS: &[&[u8]] =
        &[b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"!<arch>\n", b"BC\xc0\xde", b"\xe2\x9c\xa8", b"\xf0\x9f\x8f\x8e"];
    // LLVM's other bitstreams: `CPCH`, `DEPS`, `IDXR`...
    let stream = bytes.len() > 4 && bytes[..4].iter().all(u8::is_ascii_uppercase) && bytes[4] == 1;
    stream || STARTS.iter().any(|start| bytes.starts_with(start))
}

/// Whether a name can lead out of the directories it is looked for in.
pub(super) fn leaves(name: &str) -> bool {
    Path::new(name).components().any(|part| matches!(part, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
}

/// The file names that hold module maps, the only ones a map may refer to.
/// (Those of macOS are the same in any case.)
pub(super) fn is_map(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_ascii_lowercase();
    name.as_encoded_bytes().ends_with(b".modulemap") || name == "module.map" || name == "module_private.map"
}

/// What a module map says of the files of its modules.
#[derive(Debug, Default, PartialEq)]
struct ModuleMap {
    system: bool,
    /// The headers and the umbrella directories.
    files: Vec<String>,
    /// The maps of its `extern` modules.
    maps: Vec<String>,
}

impl ModuleMap {
    /// Reads a map as Clang's lexer does, and refuses the spellings that
    /// would need more of it.
    fn read(text: &str) -> Result<ModuleMap, String> {
        #[derive(PartialEq)]
        enum Token<'a> {
            Word(&'a str),
            Text(&'a str),
            Mark(char),
        }
        use Token::{Mark, Text, Word};
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let mut tokens = Vec::new();
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            if let Some(comment) = rest.strip_prefix("//") {
                let line = comment.split(['\n', '\r']).next().unwrap_or("");
                if line.trim_end().ends_with('\\') || line.trim_end().ends_with("??/") {
                    return Err("a comment that can go on over the next line".into());
                }
                rest = &comment[line.len()..];
            } else if let Some(comment) = rest.strip_prefix("/*") {
                rest = comment.split_once("*/").ok_or("an open comment")?.1;
            } else if let Some(string) = rest.strip_prefix('"') {
                let (name, tail) = string.split_once('"').ok_or("an open string")?;
                if name.contains(['\\', '\n', '\r']) || name.contains("??/") || tail.starts_with(is_word) {
                    return Err("a string with an escape".into());
                }
                tokens.push(Text(name));
                rest = tail;
            } else if is_word(c) {
                let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
                if rest[end..].starts_with('"') {
                    return Err("a string with a prefix".into());
                }
                tokens.push(Word(&rest[..end]));
                rest = &rest[end..];
            } else {
                if matches!(c, '\\' | '#' | '?' | '\0') {
                    return Err(format!("a {c:?} in a module map"));
                }
                if !c.is_whitespace() {
                    tokens.push(Mark(c));
                }
                rest = &rest[c.len_utf8()..];
            }
        }
        let mut map = ModuleMap::default();
        for (i, token) in tokens.iter().enumerate() {
            let next = tokens.get(i + 1);
            match (token, next) {
                (Mark('['), Some(Word("system"))) => map.system = true,
                // It takes the header out of the module.
                (Word("header"), Some(Text(_))) if i > 0 && tokens[i - 1] == Word("exclude") => {}
                (Word("header" | "umbrella"), Some(Text(name))) => map.files.push(name.to_string()),
                (Word("header"), _) => return Err("a header with no name".into()),
                (Word("extern"), _) => {
                    // `extern module A.B "FILE"`, where the names can be strings.
                    let mut at = i + 2;
                    while tokens.get(at + 1) == Some(&Mark('.')) {
                        at += 2;
                    }
                    match (next, tokens.get(at + 1)) {
                        (Some(Word("module")), Some(Text(name))) => map.maps.push(name.to_string()),
                        _ => return Err("an extern module with no map".into()),
                    }
                }
                _ => {}
            }
        }
        Ok(map)
    }
}

/// Whether a module map names a file around the directory it is in, or a map
/// that does not look like one.
pub(super) fn map_leaves(path: &Path, text: &str) -> Result<bool, String> {
    if !is_map(path) {
        return Ok(false);
    }
    let map = ModuleMap::read(text).map_err(|why| format!("{}: {why}", path.display()))?;
    Ok(map.files.iter().any(|name| leaves(name)) || map.maps.iter().any(|name| leaves(name) || !is_map(Path::new(name))))
}

/// `text` with the lines that end in `\` joined to the next, as the
/// preprocessor reads them before anything else. (Clang also takes the
/// backslash with spaces after it, and the trigraph `??/` when it is asked to.)
/// A NUL is a space for the preprocessor, but not one that can follow `\`.
pub(super) fn joined_lines(text: &str) -> std::borrow::Cow<'_, str> {
    // str::lines alone does not split a lone CR. Do this before scanning
    // directives, including in files without line continuations.
    if !text.contains(['\r', '\\', '\0']) && !text.contains("??/") {
        return text.into();
    }
    let mut joined = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let (line, tail) = rest.split_at(rest.find(['\r', '\n']).unwrap_or(rest.len()));
        // Clang treats a CR, LF or either pair as one newline.
        rest = match tail.as_bytes() {
            [b'\r', b'\n', ..] | [b'\n', b'\r', ..] => &tail[2..],
            [] => tail,
            _ => &tail[1..],
        };
        let end = line.trim_end_matches([' ', '\t', '\r', '\x0b', '\x0c']);
        match end.strip_suffix('\\').or_else(|| end.strip_suffix("??/")) {
            Some(start) => joined.push_str(start),
            None => {
                joined.push_str(line);
                joined.push('\n');
            }
        }
    }
    if joined.contains('\0') { joined.replace('\0', " ").into() } else { joined.into() }
}

/// The files that C text includes: each name, and whether it is between `<>`.
/// A name that only the preprocessor knows leaves them unknown. The lines of
/// `text` are joined.
pub(super) fn included(text: &str) -> Result<Vec<(String, bool)>, String> {
    let mut files = Vec::new();
    let prefixes = ["#", "%:", "??="];
    for line in text.trim_start_matches('\u{feff}').lines() {
        let line = line.trim_start();
        // Comments act as whitespace, including across a newline. A
        // directive can start just after a comment, or span one. Leave
        // ambiguous spellings to the preprocessor.
        let Some(directive) = prefixes.iter().find_map(|p| line.strip_prefix(p)).map(str::trim_start) else {
            if let Some((_, rest)) = line.split_once("*/")
                && prefixes.iter().any(|p| rest.contains(p))
            {
                return Err("a comment can hide a preprocessing directive".into());
            }
            continue;
        };
        if directive.starts_with("/*") {
            return Err("a comment can hide a preprocessing directive".into());
        }
        let name = directive.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next().unwrap_or("");
        if !matches!(name, "include" | "import" | "include_next" | "embed") {
            continue;
        }
        let rest = directive[name.len()..].trim_start();
        let between = |open: char, close: char| rest.strip_prefix(open)?.split_once(close).map(|(file, _)| file.to_string());
        files.push(match (between('"', '"'), between('<', '>')) {
            (Some(file), _) => (file, false),
            (_, Some(file)) => (file, true),
            _ => return Err(format!("#{name} of something else than a file's name")),
        });
    }
    Ok(files)
}

/// What the module maps and the headers of a compilation can read outside the
/// directories that are in its key.
#[cfg(unix)]
#[derive(Default)]
pub(super) struct Reach {
    /// Whether one is left out of the dependency file, with all it includes:
    /// its module says `[system]`, or the header says it of itself.
    hidden: bool,
    /// The files named from `/` or through `..`.
    files: Vec<PathBuf>,
    /// The other maps the maps name.
    maps: Vec<PathBuf>,
    /// Why some names are not known.
    unknown: Option<String>,
}

#[cfg(unix)]
impl Reach {
    /// Reads the map a `-fmodule-map-file=` names. Says whether the directory
    /// it is in has to be in the key: it has headers there, or what Clang
    /// looks for next to a map.
    pub(super) fn named_map(&mut self, path: &Path, text: &str) -> Result<bool, String> {
        if in_framework(path) {
            return Err(format!("{} is the map of a framework", path.display()));
        }
        let dir = path.parent().unwrap_or(Path::new("/"));
        let entries = fs::read_dir(dir).and_then(|entries| entries.map(|e| Ok(e?.path())).collect::<io::Result<Vec<_>>>());
        let beside = |other: &PathBuf| {
            let name = other.file_name().unwrap_or_default().to_ascii_lowercase();
            name == "module.private.modulemap" || name == "module_private.map" || name.as_encoded_bytes().ends_with(b".apinotes")
        };
        let beside = entries.map_err(|e| format!("{}: {e}", dir.display()))?.iter().any(beside);
        Ok(self.map(path, text)? || beside)
    }

    /// Reads a file of a directory in the key, its lines joined.
    pub(super) fn file(&mut self, path: &Path, text: &str) -> Result<(), String> {
        if is_map(path) {
            return self.map(path, text).map(|_| ());
        }
        self.hidden |= text.contains("system_header");
        match included(text) {
            Ok(names) => {
                for (name, searched) in names.into_iter().filter(|(name, _)| leaves(name)) {
                    if searched && !name.starts_with('/') {
                        self.unknown.get_or_insert_with(|| format!("{} includes <{name}>", path.display()));
                    } else {
                        self.files.push(path.with_file_name(name));
                    }
                }
            }
            Err(why) => {
                self.unknown.get_or_insert_with(|| format!("{}: {why}", path.display()));
            }
        }
        Ok(())
    }

    /// Whether a file has a name relative to the directory of the map.
    fn map(&mut self, path: &Path, text: &str) -> Result<bool, String> {
        let map = ModuleMap::read(text).map_err(|why| format!("{}: {why}", path.display()))?;
        self.hidden |= map.system;
        let mut relative = false;
        for name in &map.files {
            if !leaves(name) {
                relative = true;
            } else if in_framework(path) && !name.starts_with('/') {
                self.unknown.get_or_insert_with(|| format!("{} names {name}", path.display()));
            } else {
                self.files.push(path.with_file_name(name));
            }
        }
        relative |= map.maps.iter().any(|name| !leaves(name));
        self.maps.extend(map.maps.iter().map(|name| path.with_file_name(name)));
        Ok(relative)
    }

    /// The files and the maps that are not named from inside a directory.
    pub(super) fn outside(&self) -> impl Iterator<Item = &PathBuf> {
        self.files.iter().chain(&self.maps)
    }

    /// Why an edit of some header could go unseen. `inside` tells the files
    /// that are in the key, `pasted` whether some paste tokens.
    pub(super) fn check(&self, inside: impl Fn(&Path) -> bool, pasted: bool) -> Result<(), String> {
        if let Some(map) = self.maps.iter().find(|map| !inside(map) || !is_map(map)) {
            return Err(format!("the module map {} is not in the key", map.display()));
        }
        if let Some(map) = self.maps.iter().find(|map| names_from_a_link(map)) {
            return Err(format!("the module map {} is a link and names other files", map.display()));
        }
        if !self.hidden {
            return Ok(()); // The dependency file names all that was read.
        }
        if let Some(file) = self.files.iter().find(|file| !inside(file)) {
            return Err(format!("a system module can read {}, which is not in the key", file.display()));
        }
        if let Some(file) = self.files.iter().find(|file| names_from_a_link(file)) {
            return Err(format!("a system module can read files next to the link {}, which are not in the key", file.display()));
        }
        if let Some(why) = &self.unknown {
            return Err(format!("a system module can read files that are not in the key: {why}"));
        }
        match pasted {
            true => Err("a system module can paste tokens that depend on inputs outside the key".into()),
            false => Ok(()),
        }
    }
}

/// Whether `path` is a link to another directory, and what it leads to names
/// other files. Clang looks for these from the directory of the link, where
/// nothing was read. (In a directory that is a link, `..` and the names both
/// start from where it leads.)
#[cfg(unix)]
fn names_from_a_link(path: &Path) -> bool {
    let Ok(real) = path.canonicalize() else { return false };
    let dir = path.parent().and_then(|dir| dir.canonicalize().ok());
    if real.is_dir() || dir.as_deref() == real.parent() {
        return false;
    }
    let Ok(bytes) = fs::read(&real) else { return true };
    let text = String::from_utf8_lossy(&bytes);
    if is_map(path) {
        ModuleMap::read(&text).map_or(true, |map| !map.files.is_empty() || !map.maps.is_empty())
    } else {
        !is_binary(&bytes) && super::quoted_includes(&text).map_or(true, |names| !names.is_empty())
    }
}

#[cfg(unix)]
fn in_framework(path: &Path) -> bool {
    path.ancestors().any(|dir| dir.extension().is_some_and(|e| e == "framework"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_module_map_names() {
        let strings = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let read = |text: &str| ModuleMap::read(text).map(|map| (map.system, map.files, map.maps));
        let text = "/* header \"no.h\" */ framework module \"A-B\" [extern_c] [ system ] { // umbrella \"no\"\n\
                    umbrella header \"A.h\"\n requires cplusplus, !objc\n exclude header \"out.h\"\n\
                    explicit module S { private textual header \"s/S.h\" { size 12 } export * }\n\
                    link framework \"L\" config_macros [exhaustive] X, Y conflict B.C, \"why\" }\n\
                    module M { umbrella \"dir\" module * { export * } }\n extern module E.\"F G\".H \"e/E.modulemap\"\n";
        assert_eq!(read(text), Ok((true, strings(&["A.h", "s/S.h", "dir"]), strings(&["e/E.modulemap"]))));
        assert_eq!(read("module M { header \"m.h\" }"), Ok((false, strings(&["m.h"]), Vec::new())));
        assert_eq!(read(""), Ok((false, Vec::new(), Vec::new())));
        for text in [
            "module M { header \"a\\\"b.h\" }",
            "module M { header R\"(m.h)\" }",
            "module M { header \"open }",
            "module M { header m.h }",
            "module M { /* open }",
            "module M { // on \\\n header \"m.h\" }",
            "extern module M",
            "extern \"m\"",
            "#pragma clang module contents\n",
            "module M [sys\\\ntem] {}",
        ] {
            assert!(read(text).is_err(), "{text}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_gcc_next_to_swift_gives_headers_even_with_a_sysroot() {
        let temp = crate::private_tmp::PrivateDir::new("swift-gcc").unwrap();
        let frontend = temp.path().join("usr/bin/swift-frontend");
        assert!(beside(&frontend, true).is_err());
        fs::create_dir_all(frontend.parent().unwrap()).unwrap();
        fs::write(&frontend, "").unwrap();
        assert_eq!(beside(&frontend, true), Ok(Vec::new()));
        fs::create_dir_all(temp.path().join("usr/lib/gcc")).unwrap();
        assert!(beside(&frontend, true).unwrap_err().contains("the GCC in"));
        // Any program that is there says it for a Swift in `/usr`.
        let mut programs = fs::read_dir("/usr/bin").unwrap().map(|entry| entry.unwrap());
        let usr = programs.find(|entry| entry.file_type().unwrap().is_file()).unwrap().path();
        assert_eq!(beside(&usr, true), Ok(host(true)));
        assert_eq!(beside(&usr, false), Ok(vec![TARGETS.into()]));
    }

    #[cfg(unix)]
    #[test]
    fn what_a_compiler_writes_is_no_header() {
        let object = fs::read(std::env::current_exe().unwrap()).unwrap();
        assert!(is_binary(&object));
        for bytes in [&b"IDXR\x01\0"[..], b"!<arch>\n", b"\xe2\x9c\xa8\x0e\x01"] {
            assert!(is_binary(bytes), "{bytes:?}");
        }
        for bytes in [&b""[..], b"\0#include", b"INIT(\0)", b"/* \xe9 */\0", b"\xef\xbb\xbfint a;\0"] {
            assert!(!is_binary(bytes), "{bytes:?}");
        }
    }

    #[test]
    fn two_writes_in_one_tick_have_different_keys() {
        let temp = crate::private_tmp::PrivateDir::new("swift-tick").unwrap();
        let path = temp.path().join("stdlib.h");
        fs::write(&path, "#define EXIT_FAILURE 1").unwrap();
        // Keep the same clock and metadata, including ctime, even on a
        // filesystem that can tell the writes apart.
        let meta = fs::metadata(&path).unwrap();
        let tick = meta.modified().unwrap();
        assert!(!crate::store::settled(&meta, tick));
        let key = || {
            let mut h = Hasher::derive_key("test");
            key_entry(&mut h, &path, Some(&meta), tick).unwrap();
            h.hex()
        };
        let first = key();
        fs::write(&path, "#define EXIT_FAILURE 2").unwrap();
        fs::File::options().write(true).open(&path).unwrap().set_modified(tick).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), tick);
        assert_ne!(first, key());
        assert_eq!(key(), key());
    }

    #[test]
    fn only_a_settled_stamp_can_stand_in_for_the_bytes() {
        let temp = crate::private_tmp::PrivateDir::new("swift-stamp").unwrap();
        let path = temp.path().join("a.h");
        fs::write(&path, "one").unwrap();
        let meta = fs::metadata(&path).unwrap();
        let tick = meta.modified().unwrap();
        let key = |at| key_entry(&mut Hasher::derive_key("test"), &path, Some(&meta), at);
        fs::write(&path, "longer").unwrap();
        assert!(key(tick).is_err());
        fs::remove_file(&path).unwrap();
        assert!(key(tick).is_err());
        assert!(key(tick + std::time::Duration::from_secs(3)).is_ok());
    }

    #[test]
    fn a_tree_is_what_its_files_and_their_stamps_say() {
        let temp = crate::private_tmp::PrivateDir::new("swift-headers").unwrap();
        let dir = temp.path().join("include");
        let digest = || {
            let mut h = Hasher::derive_key("test");
            key_tree(&mut h, &dir, &mut 0).map(|()| h.hex()).unwrap()
        };
        let mut seen = vec![digest()];
        for (name, text) in [("a.h", "one"), ("a.h", "two!"), ("sub/b.h", "")] {
            fs::create_dir_all(dir.join(name).parent().unwrap()).unwrap();
            fs::write(dir.join(name), text).unwrap();
            let mut now = digest();
            let again = digest();
            if now != again {
                // A file can cross the settled-stamp boundary between two walks.
                now = again;
                assert_eq!(now, digest());
            }
            assert!(!seen.contains(&now), "{name}: {text}");
            seen.push(now);
        }
        fs::remove_file(dir.join("sub/b.h")).unwrap();
        assert!(!seen.contains(&digest()));
        // The headers of a package can be links to another place.
        #[cfg(unix)]
        {
            let other = temp.path().join("other.h");
            fs::write(&other, "one").unwrap();
            std::os::unix::fs::symlink(&other, dir.join("link.h")).unwrap();
            let before = digest();
            fs::write(&other, "three").unwrap();
            assert_ne!(before, digest());
        }
        assert!(key_tree(&mut Hasher::derive_key("test"), &dir, &mut (MAX_HEADERS - 1)).is_err());
    }
}
