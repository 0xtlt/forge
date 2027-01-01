//! Recover a single negative search result from a frontend dependency file.
//! A literal first directive must have been processed. If it resolved in
//! an explicit -I directory, the earlier source-directory candidate missed.
//! Changing that directory while writing a sibling object is harmless for
//! this candidate only. All other candidates keep the full parent check.
use crate::native_objects::{self as native, Key};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

fn simple(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn lookup<'a>(source: &'a str, opts: &[String], chosen: &Path) -> Option<&'a str> {
    let line = source.lines().next()?.trim();
    let name = line
        .strip_prefix("#include")?
        .trim_start()
        .strip_prefix('"')?
        .strip_suffix('"')?;
    if !simple(name) || chosen.file_name()? != name {
        return None;
    }
    let mut inc = Vec::new();
    for arg in opts {
        if let Some(dir) = arg.strip_prefix("-I") {
            if !simple(dir) || inc.contains(&dir) || (!cfg!(target_os = "linux") && !inc.is_empty())
            {
                return None;
            }
            inc.push(dir);
        } else if !(arg.starts_with("-O")
            || arg.starts_with("-std=")
            || arg.starts_with("-D")
            || arg.starts_with("-U"))
        {
            return None;
        }
    }
    inc.iter()
        .any(|dir| chosen == Path::new(dir).join(name))
        .then_some(name)
}

pub(super) fn missing(
    cwd: &Path,
    c: &native::Compile,
    key: &Key,
    inputs: &[PathBuf],
) -> Option<PathBuf> {
    if !simple(&c.source)
        || inputs.first()?.as_os_str() != OsStr::new(&c.source)
        || !c.pch.is_empty()
        || native::DIRECT_INCLUDE_ENV
            .iter()
            .any(|k| std::env::var_os(k).is_some())
    {
        return None;
    }
    let source = cwd.join(&c.source);
    let mut local = key
        .file_records
        .iter()
        .filter(|r| r.path.parent() == Some(cwd));
    let rec = local.next()?;
    if rec.path != source || rec.is_symlink || local.next().is_some() {
        return None;
    }
    let scan = rec.scan.as_ref()?;
    if !scan.computed.is_empty() {
        return None;
    }
    let mut quoted = scan
        .directives
        .iter()
        .filter(|d| d.kind == native::IncludeKind::Quote);
    let first = quoted.next()?;
    if first.next || quoted.next().is_some() {
        return None;
    }
    let chosen = inputs.get(1)?;
    let dir = cwd.join(chosen.parent()?);
    if !dir.symlink_metadata().ok()?.is_dir() {
        return None;
    }
    let text = std::fs::read_to_string(source).ok()?;
    let name = lookup(&text, &c.options, chosen)?;
    if first.name != name || crate::hash::hex_of(text.as_bytes()) != rec.sha {
        return None;
    }
    Some(cwd.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_literal_first_directive_with_an_explicit_search_root() {
        let text = "#include \"api.h\"\n#include <stdio.h>\n";
        let opts = ["-O3".to_owned(), "-Iinc".to_owned()];
        let path = Path::new("inc/api.h");
        assert_eq!(lookup(text, &opts, path), Some("api.h"));
        let more = ["-Ifirst".to_owned(), "-Iinc".to_owned()];
        assert_eq!(
            lookup(text, &more, path),
            cfg!(target_os = "linux").then_some("api.h")
        );
        for input in [
            "#if 1\n#include \"api.h\"\n#endif",
            "#include NAME",
            "#include_next \"api.h\"",
            "#include \"../api.h\"",
            "#include \"api.h\" /* ... */",
            "#include <api.h>",
            "#include \"other.h\"",
        ] {
            assert!(lookup(input, &opts, path).is_none());
        }
        for flag in [
            "-include", "-imacros", "-I.", "-Iinc", "-I../dir", "-x", "-Xclang",
        ] {
            let mut other = opts.to_vec();
            other.push(flag.to_owned());
            assert!(lookup(text, &other, path).is_none(), "{flag}");
        }
        for name in ["api.h", "other/api.h", "/inc/api.h", "inc/other.h"] {
            assert!(lookup(text, &opts, Path::new(name)).is_none());
        }
    }
}
