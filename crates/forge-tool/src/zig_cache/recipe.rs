//! A build.zig is a program. Hashing its directory cannot establish that it
//! has no other inputs or effects. Accept only complete, declarative installs
//! with literal paths and no package resolution. Unknown syntax, scripts,
//! external commands and host toolchains all go through Zig's build runner.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};

use super::{absent, tree};
use crate::store;

fn read(path: &Path) -> Option<String> {
    let mut text = String::new();
    store::open_regular(path)
        .ok()?
        .take(65537)
        .read_to_string(&mut text)
        .ok()?;
    (text.len() <= 65536 && text.is_ascii()).then_some(text)
}

// Only regular files encountered by the walk count as inputs. Looking up
// a spelling with stat alone could follow an alias into the excluded tree.
pub(super) enum Recipe {
    Files(BTreeMap<PathBuf, PathBuf>),
    Library { source: PathBuf, name: String },
}

impl Recipe {
    pub fn covered(&self, input: &tree::Snapshot) -> bool {
        match self {
            Self::Files(files) => files.values().all(|path| input.files.contains_key(path)),
            Self::Library { source, .. } => input.files.contains_key(source),
        }
    }

    pub fn matches(
        &self,
        input: &tree::Snapshot,
        output: &tree::Snapshot,
        work: &tree::Snapshot,
    ) -> bool {
        // Count the root and every parent once. This also rejects extra
        // directories and links, which are absent from the regular file map.
        match self {
            Self::Files(files) => {
                let entries: BTreeSet<_> = files.keys().flat_map(|p| p.ancestors()).collect();
                entries.len() == output.entries
                    && files.iter().all(|(dest, source)| {
                        output
                            .files
                            .get(dest)
                            .is_some_and(|sha| Some(sha) == input.files.get(source))
                    })
            }
            Self::Library { name, .. } => {
                // An archive under the expected name could still belong to
                // another writer. Require Zig's private copy of its bytes.
                output.entries == 3
                    && [format!("lib/lib{name}.a"), format!("lib/{name}.lib")]
                        .iter()
                        .map(Path::new)
                        .any(|path| {
                            output.files.get(path).is_some_and(|sha| {
                                work.files.iter().any(|(file, digest)| {
                                    file.file_name() == path.file_name() && digest == sha
                                })
                            })
                        })
            }
        }
    }
}

struct Parser<'a>(&'a str, Option<&'a Path>);

impl<'a> Parser<'a> {
    fn token(&mut self) -> Option<&'a str> {
        loop {
            self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
            if !self.0.starts_with("//") {
                break;
            }
            self.0 = self.0.split_once('\n')?.1;
        }
        let bytes = self.0.as_bytes();
        let n = match bytes.first()? {
            b'"' => {
                let value = self.0[1..].split_once('"')?.0;
                if value.is_empty()
                    || !value
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"./-_".contains(&b))
                {
                    return None;
                }
                value.len() + 2
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => bytes
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
                .count(),
            _ => 1,
        };
        let (token, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(token)
    }

    fn expect(&mut self, sequence: &str) -> Option<()> {
        for expected in sequence.split_ascii_whitespace() {
            if self.token()? != expected {
                return None;
            }
        }
        Some(())
    }

    fn path(&mut self) -> Option<&'a Path> {
        let path = Path::new(self.token()?.strip_prefix('"')?.strip_suffix('"')?);
        let excluded = self.1.is_some_and(|target| {
            path.components().count() >= target.components().count()
                && path
                    .iter()
                    .zip(target)
                    .all(|(a, b)| a.eq_ignore_ascii_case(b))
        });
        (tree::relative(path) && !excluded).then_some(path)
    }

    // One Zig-only static library. No C compilation, system libraries,
    // transitive imports, inline assembly, generated inputs or embeds.
    fn library(&mut self, dir: &Path, args: &[OsString]) -> Option<Recipe> {
        let mut cpu = args
            .iter()
            .filter(|arg| arg.as_encoded_bytes().starts_with(b"-Dcpu="));
        if cpu.next()? != "-Dcpu=baseline" || cpu.next().is_some() {
            return None;
        }
        self.expect("target = b . standardTargetOptions ( . { } ) ;")?;
        self.expect("const optimize = b . standardOptimizeOption ( . { } ) ;")?;
        self.expect("const")?;
        let name = self.token()?;
        self.expect("= b . addLibrary ( . { . name =")?;
        let artifact = self.path()?;
        if artifact.components().count() != 1 {
            return None;
        }
        self.expect(", . linkage = . static , . root_module = b . createModule ( . { . root_source_file = b . path (")?;
        let source = self.path()?;
        if source.extension()? != "zig" {
            return None;
        }
        let text = read(&dir.join(source))?;
        if text.contains('@') || text.contains("asm") {
            return None;
        }
        self.expect(") , . target = target , . optimize = optimize")?;
        self.end_initializer()?;
        self.end_initializer()?;
        self.expect("; b . installArtifact (")?;
        if self.token()? != name {
            return None;
        }
        self.expect(") ;")?;
        Some(Recipe::Library {
            source: source.to_owned(),
            name: artifact.to_str()?.to_owned(),
        })
    }

    // A package can describe itself without requesting any dependencies.
    // Unknown fields or a nonempty dependency table need real resolution.
    fn package(&mut self) -> Option<()> {
        self.expect(". {")?;
        loop {
            match self.token()? {
                "." => (),
                "}" => return self.0.trim_ascii().is_empty().then_some(()),
                _ => return None,
            }
            let field = self.token()?;
            self.expect("=")?;
            match field {
                "dependencies" => self.expect(". { }")?,
                "version" | "minimum_zig_version" => {
                    self.path()?;
                }
                "fingerprint" => {
                    self.expect("0")?;
                    let hex = self.token()?.strip_prefix('x')?;
                    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return None;
                    }
                }
                "name" => {
                    self.expect(".")?;
                    if !self.token()?.as_bytes().first()?.is_ascii_alphabetic() {
                        return None;
                    }
                }
                "paths" => {
                    self.expect(". {")?;
                    loop {
                        let value = self.token()?;
                        if value == "}" {
                            break;
                        }
                        if !value.starts_with('"') {
                            return None;
                        }
                        match self.token()? {
                            "," => (),
                            "}" => break,
                            _ => return None,
                        }
                    }
                }
                _ => return None,
            }
            match self.token()? {
                "," => (),
                "}" => return self.0.trim_ascii().is_empty().then_some(()),
                _ => return None,
            }
        }
    }

    fn end_initializer(&mut self) -> Option<()> {
        match self.token()? {
            "," => self.expect("} )"),
            "}" => self.expect(")"),
            _ => None,
        }
    }

    fn install(&mut self, dir: &Path, args: &[OsString]) -> Option<Recipe> {
        self.expect(
            "const std = @ import ( \"std\" ) ; pub fn build ( b : * std . Build ) void {",
        )?;
        let mut paths = BTreeSet::new();
        let mut files = BTreeMap::new();
        loop {
            match self.token()? {
                "b" => {
                    self.expect(". installFile (")?;
                    let source = self.path()?;
                    if !dir.join(source).is_file() {
                        return None;
                    }
                    self.expect(",")?;
                    let dest = self.path()?;
                    // Leave the public prefix with Zig if the private install
                    // would be too deep for the publication walk.
                    if dest.components().count() > tree::MAX_DEPTH {
                        return None;
                    }
                    files.insert(dest.to_owned(), source.to_owned());
                    let dest = dest.to_str()?.to_ascii_lowercase();
                    // Competing writes can make a successful install
                    // nondeterministic, including on case-folding hosts.
                    let path = Path::new(&dest)
                        .components()
                        .collect::<std::path::PathBuf>();
                    if !paths.insert(path) {
                        return None;
                    }
                    self.expect(") ;")?;
                }
                "const" if paths.is_empty() => {
                    let library = self.library(dir, args)?;
                    self.expect("}")?;
                    return self.0.trim_ascii().is_empty().then_some(library);
                }
                "}" if !paths.is_empty() && self.0.trim_ascii().is_empty() => {
                    return Some(Recipe::Files(files));
                }
                _ => return None,
            }
        }
    }
}

pub(super) fn closed(dir: &Path, args: &[OsString], target: Option<&Path>) -> bool {
    parse(dir, args, target).is_some()
}

pub(super) fn parse(dir: &Path, args: &[OsString], target: Option<&Path>) -> Option<Recipe> {
    let package = dir.join("build.zig.zon");
    if (!absent(&package)
        && !read(&package).is_some_and(|text| Parser(&text, target).package().is_some()))
        || !absent(&dir.join("zig-pkg"))
        || args.iter().any(|arg| arg == "--system")
    {
        return None;
    }
    Parser(&read(&dir.join("build.zig"))?, target).install(dir, args)
}
