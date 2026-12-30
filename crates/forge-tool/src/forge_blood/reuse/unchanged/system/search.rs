//! Reconstruct the dynamic ELF searches and reconcile them with LLD's
//! dependency file. Only accept the small script language used by the
//! system libraries. A search we cannot reproduce belongs to Blood.
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

struct Search {
    dirs: Vec<PathBuf>,
    found: BTreeSet<PathBuf>,
    missing: BTreeSet<PathBuf>,
}

impl Search {
    fn first(&mut self, candidates: impl Iterator<Item = PathBuf>) -> Option<()> {
        for path in candidates {
            match fs::metadata(&path) {
                Ok(meta) if meta.is_file() => {
                    self.found.insert(path);
                    return Some(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    self.missing.insert(path);
                    if self.missing.len() > 1024 {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn library(&mut self, name: &str) -> Option<()> {
        if !simple(name) {
            return None;
        }
        let so = format!("lib{name}.so");
        let ar = format!("lib{name}.a");
        // The archive in one directory precedes the DSO in the next.
        self.first(
            self.dirs
                .clone()
                .into_iter()
                .flat_map(|dir| [dir.join(&so), dir.join(&ar)]),
        )
    }

    fn input(&mut self, script: &Path, name: &str) -> Option<()> {
        if let Some(lib) = name.strip_prefix("-l") {
            return self.library(lib);
        }
        if Path::new(name).is_absolute() && name.split('/').skip(1).all(simple) {
            return self.first(std::iter::once(PathBuf::from(name)));
        }
        if !simple(name) {
            return None;
        }
        // LLD considers a bare script operand next to the script, in
        // the working directory and finally in the -L search list.
        let local = [
            script.parent()?.join(name),
            std::env::current_dir().ok()?.join(name),
        ];
        self.first(
            local
                .into_iter()
                .chain(self.dirs.clone().into_iter().map(|dir| dir.join(name))),
        )
    }

    fn script(&mut self, path: &Path, text: &str) -> Option<()> {
        let mut text = text.trim();
        while let Some(comment) = text.strip_prefix("/*") {
            text = comment.split_once("*/")?.1.trim_start();
        }
        if let Some(rest) = text.strip_prefix("OUTPUT_FORMAT(elf64-x86-64)") {
            text = rest.trim_start();
        }
        let list = text
            .strip_prefix("GROUP")
            .or_else(|| text.strip_prefix("INPUT"))?
            .trim()
            .strip_prefix('(')?
            .strip_suffix(')')?;
        let mut nested = false;
        let mut words = list.split_ascii_whitespace();
        while let Some(word) = words.next() {
            match word {
                "AS_NEEDED" if !nested && words.next()? == "(" => nested = true,
                ")" if nested => nested = false,
                other => self.input(path, other)?,
            }
        }
        (!nested).then_some(())
    }
}

fn simple(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with(['-', '.'])
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-+".contains(&b))
}

// Only direct ELF options already classified by link_objects reach here.
// The Blood input block must have its own, independent proof.
pub(super) fn resolve(
    flags: &[String],
    objects: &[String],
    hosts: &mut BTreeSet<PathBuf>,
) -> Option<BTreeSet<PathBuf>> {
    let mut search = Search {
        dirs: Vec::new(),
        found: BTreeSet::new(),
        missing: BTreeSet::new(),
    };
    let mut libraries = BTreeSet::new();
    let mut flags = flags.iter().map(String::as_str);
    while let Some(arg) = flags.next() {
        match arg {
            "-m" | "-z" | "-dynamic-linker" | "--dynamic-linker" | "-u" | "-rpath" => {
                flags.next()?;
            }
            "-static" | "-Bstatic" | "-Bdynamic" => return None,
            _ if arg.starts_with("--sysroot") => return None,
            _ if arg.starts_with("-L") => {
                let dir = if arg == "-L" {
                    flags.next()?
                } else {
                    &arg[2..]
                };
                if !Path::new(dir).is_absolute() || search.dirs.len() >= 128 {
                    return None;
                }
                search.dirs.push(PathBuf::from(dir));
            }
            _ if arg.starts_with("-l") => {
                libraries.insert(if arg == "-l" {
                    flags.next()?
                } else {
                    &arg[2..]
                });
            }
            _ if arg.starts_with('-') || objects.iter().any(|o| o == arg) => {}
            _ => {
                let path = Path::new(arg);
                if !path.is_absolute()
                    || !matches!(
                        path.file_name()?.to_str()?,
                        "Scrt1.o"
                            | "crt1.o"
                            | "crti.o"
                            | "crtbeginS.o"
                            | "crtbegin.o"
                            | "crtendS.o"
                            | "crtend.o"
                            | "crtn.o"
                    )
                {
                    return None;
                }
                search.found.insert(path.to_owned());
            }
        }
    }
    for lib in libraries {
        search.library(lib)?;
    }
    // Inspect every dependency, including libraries pulled in by other
    // scripts. Reject thin archives and unknown file formats.
    for path in hosts.iter() {
        if !path.is_absolute() {
            return None;
        }
        let mut file = crate::store::open_nonblocking(path, false).ok()?;
        let mut header = [0; 8];
        file.read_exact(&mut header).ok()?;
        if header.starts_with(b"\x7fELF") || &header == b"!<arch>\n" {
            continue;
        }
        let mut text = String::from_utf8(header.to_vec()).ok()?;
        if file.take(16384).read_to_string(&mut text).ok()? == 16384 {
            return None;
        }
        search.script(path, &text)?;
    }
    if search.found != *hosts {
        return None;
    }
    for dir in search.dirs {
        hosts.insert(dir.parent()?.to_owned());
        hosts.insert(dir);
    }
    Some(search.missing)
}
