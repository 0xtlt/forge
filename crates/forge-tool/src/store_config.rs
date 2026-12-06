//! `[store] path` in `.forge/config.toml` files: read, and set or unset by splicing the text (`toml_edit` here cannot print).

use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::store;

pub const FILE_NAME: &str = "config.toml";

/// The config file of the directory `dir` (a project, or a tree of them).
pub fn project_file(dir: &Path) -> PathBuf {
    dir.join(".forge").join(FILE_NAME)
}

/// The global config file.
pub fn global_file(forge_home: &Path) -> PathBuf {
    forge_home.join(FILE_NAME)
}

type Doc<'a> = toml_edit::Document<&'a str>;

fn parse(text: &str) -> Result<Doc<'_>, String> {
    Doc::parse(text).map_err(|e| match e.span() {
        Some(span) => format!("line {}: {}", text[..span.start.min(text.len())].matches('\n').count() + 1, e.message().trim()),
        None => e.message().trim().to_string(),
    })
}

/// `~` and `~/...` are below `home`; other relative paths below `base`.
pub fn expand_path(raw: &str, base: &Path, home: Option<&Path>) -> PathBuf {
    let rest = if raw == "~" { Some("") } else { raw.strip_prefix("~/") };
    match (rest, home) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => base.join(raw),
    }
}

/// The text of `store.path` in `text`, if it is set.
fn store_path_value(doc: &Doc) -> Result<Option<String>, String> {
    let Some(store) = doc.get("store") else { return Ok(None) };
    let store = store.as_table_like().ok_or("`store` is not a table")?;
    let Some(path) = store.get("path") else { return Ok(None) };
    let path = path.as_str().ok_or("`store.path` is not a string")?;
    if path.is_empty() {
        return Err("`store.path` is empty".into());
    }
    Ok(Some(path.to_string()))
}

/// The store directory `file` names, resolved against `base`; `Ok(None)` when the file or key is missing.
pub fn read_store_path(file: &Path, base: &Path, home: Option<&Path>) -> Result<Option<PathBuf>, String> {
    let text = match fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    Ok(store_path_value(&parse(&text)?)?.map(|raw| expand_path(&raw, base, home)))
}

/// `value` as a TOML string.
fn toml_string(value: &str) -> String {
    let plain = |c: char| !c.is_control() && c != '"' && c != '\\';
    if value.chars().all(plain) {
        return format!("\"{value}\"");
    }
    if !value.contains('\'') && !value.chars().any(char::is_control) {
        return format!("'{value}'");
    }
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn line_start(text: &str, at: usize) -> usize {
    text[..at].rfind('\n').map_or(0, |i| i + 1)
}

/// Just past the newline that ends the line `at` is on (or the end).
fn line_end(text: &str, at: usize) -> usize {
    text[at..].find('\n').map_or(text.len(), |i| at + i + 1)
}

fn splice(text: &str, range: Range<usize>, with: &str) -> String {
    [&text[..range.start], with, &text[range.end..]].concat()
}

fn insert_line(text: &str, at: usize, line: &str) -> String {
    let mut out = text[..at].to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(line);
    out.push('\n');
    out.push_str(&text[at..]);
    out
}

fn no_span() -> String {
    "the parser gave no position to edit at".into()
}

/// `text` with `store.path` set to `value`.
pub fn set_store_path(text: &str, value: &str) -> Result<String, String> {
    let doc = parse(text)?;
    let quoted = toml_string(value);
    let out = match doc.get("store") {
        None => {
            let mut out = text.to_string();
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            if !out.trim().is_empty() {
                out.push('\n');
            }
            out + &format!("[store]\npath = {quoted}\n")
        }
        Some(item) => {
            let store = item.as_table_like().ok_or("`store` is not a table")?;
            if let Some(path) = store.get("path") {
                let span = path.as_value().ok_or("`store.path` is not a string")?.span().ok_or_else(no_span)?;
                splice(text, span, &quoted)
            } else if let Some(table) = item.as_table() {
                if table.is_dotted() {
                    // `store.x = ...` at the top: a `[store]` header would define it twice.
                    let end = store.iter().filter_map(|(_, v)| v.span()).map(|s| s.end).max().ok_or_else(no_span)?;
                    insert_line(text, line_end(text, end), &format!("store.path = {quoted}"))
                } else if table.is_implicit() {
                    // Only `[store.sub]` so far: `[store]` may still be defined once.
                    insert_line(text, text.len(), &format!("[store]\npath = {quoted}"))
                } else {
                    let header = table.span().ok_or_else(no_span)?;
                    insert_line(text, line_end(text, header.end), &format!("path = {quoted}"))
                }
            } else {
                let inline = item.as_inline_table().ok_or("`store` is not a table")?;
                let span = inline.span().ok_or_else(no_span)?;
                if inline.is_empty() {
                    splice(text, span, &format!("{{ path = {quoted} }}"))
                } else {
                    splice(text, span.start + 1..span.start + 1, &format!(" path = {quoted},"))
                }
            }
        }
    };
    match store_path_value(&parse(&out)?) {
        Ok(Some(v)) if v == value => Ok(out),
        _ => Err("could not set `store.path` here; edit the file by hand".into()),
    }
}

/// `text` without `store.path` or a `[store]` it leaves empty; `None` when it has none.
pub fn unset_store_path(text: &str) -> Result<Option<String>, String> {
    let doc = parse(text)?;
    let Some(item) = doc.get("store") else { return Ok(None) };
    let store = item.as_table_like().ok_or("`store` is not a table")?;
    let Some((key, value)) = store.get_key_value("path") else { return Ok(None) };
    let by_hand = || "`store.path` shares its line with other keys; edit the file by hand".to_string();
    if item.is_inline_table() {
        return Err(by_hand());
    }
    let (key, value) = (key.span().ok_or_else(no_span)?, value.span().ok_or_else(no_span)?);
    let (start, end) = (line_start(text, key.start), line_end(text, value.end));
    let before = text[start..key.start].trim();
    let after = text[value.end..end].trim();
    if !(before.is_empty() || before.ends_with('.')) || !(after.is_empty() || after.starts_with('#')) {
        return Err(by_hand());
    }
    let mut out = splice(text, start..end, "");
    let emptied = parse(&out)?.get("store").and_then(|s| s.as_table()).filter(|t| t.is_empty() && !t.is_implicit() && !t.is_dotted()).and_then(|t| t.span());
    if let Some(header) = emptied {
        let (start, mut end) = (line_start(&out, header.start), line_end(&out, header.end));
        let rest_blank = loop {
            let next = line_end(&out, end);
            let line = out[end..next].trim();
            if line.starts_with('#') {
                break false;
            }
            if next == end || line.starts_with('[') {
                break true;
            }
            end = next;
        };
        if rest_blank {
            // Also the blank line `set_store_path` put above a header it appended.
            let start = if out[..start].ends_with("\n\n") { start - 1 } else { start };
            out = splice(&out, start..end, "");
        }
    }
    if out.trim().is_empty() {
        out.clear();
    }
    match store_path_value(&parse(&out)?) {
        Ok(None) => Ok(Some(out)),
        _ => Err("could not remove `store.path` here; edit the file by hand".into()),
    }
}

/// The text of `file`, if any; a link is refused because the rename would replace it.
fn read_existing(file: &Path) -> Result<Option<(String, fs::Metadata)>, String> {
    match fs::symlink_metadata(file) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
        Ok(md) if md.file_type().is_symlink() => Err("is a symbolic link; edit the file it points to by hand".into()),
        Ok(md) if !md.is_file() => Err("is not a regular file".into()),
        Ok(md) => fs::read_to_string(file).map(|text| Some((text, md))).map_err(|e| e.to_string()),
    }
}

/// Writes `text` to a fresh sibling of `file` and renames it over `file`.
fn write_atomic(file: &Path, text: &str, existing: Option<&fs::Metadata>, private: bool) -> io::Result<()> {
    let tmp = store::temp_sibling(file);
    let mut options = fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, if private { 0o600 } else { 0o644 });
    #[cfg(not(unix))]
    let _ = private;
    let result = options.open(&tmp).and_then(|mut f| {
        f.write_all(text.as_bytes())?;
        if let Some(md) = existing {
            f.set_permissions(md.permissions())?;
        }
        f.sync_all()
    });
    match result.and_then(|()| fs::rename(&tmp, file)) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Sets `store.path` in `file`; `private` makes new directories and files owner-only.
pub fn set(file: &Path, value: &str, private: bool) -> Result<(), String> {
    if value.is_empty() {
        return Err("the store path is empty".into());
    }
    let existing = read_existing(file)?;
    let out = set_store_path(existing.as_ref().map_or("", |(text, _)| text), value)?;
    if let Some(dir) = file.parent() {
        let made = if private { store::create_private_dir_all(dir) } else { fs::create_dir_all(dir) };
        made.map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    write_atomic(file, &out, existing.as_ref().map(|(_, md)| md), private).map_err(|e| e.to_string())
}

/// Removes `store.path` from `file` (and the file once empty); `false` when it was not set.
pub fn unset(file: &Path) -> Result<bool, String> {
    let Some((text, md)) = read_existing(file)? else { return Ok(false) };
    match unset_store_path(&text)? {
        None => Ok(false),
        Some(out) if out.is_empty() => fs::remove_file(file).map(|()| true).map_err(|e| e.to_string()),
        Some(out) => write_atomic(file, &out, Some(&md), false).map(|()| true).map_err(|e| e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_ok(text: &str, value: &str) -> String {
        set_store_path(text, value).unwrap_or_else(|e| panic!("{e}\n{text}"))
    }

    fn unset_ok(text: &str) -> String {
        unset_store_path(text).unwrap_or_else(|e| panic!("{e}\n{text}")).unwrap_or_else(|| panic!("nothing to unset in\n{text}"))
    }

    #[test]
    fn set_adds_a_store_table_and_keeps_everything_else() {
        assert_eq!(set_ok("", "/projects/.forge-store"), "[store]\npath = \"/projects/.forge-store\"\n");
        let text = "# my settings\ntop = 1 # why\n\n[other]\nkey = \"v\"  # keep me\n";
        let out = set_ok(text, "/s");
        assert_eq!(out, format!("{text}\n[store]\npath = \"/s\"\n"));
        assert_eq!(set_ok("a = 1", "/s"), "a = 1\n\n[store]\npath = \"/s\"\n");
    }

    #[test]
    fn set_replaces_only_the_value() {
        let text = "[store]\n# where\npath = '/old'   # trailing\nother = 2\n\n[next]\nx = 1\n";
        assert_eq!(set_ok(text, "/new"), "[store]\n# where\npath = \"/new\"   # trailing\nother = 2\n\n[next]\nx = 1\n");
        assert_eq!(set_ok("store.path = \"/a\"\n", "/b"), "store.path = \"/b\"\n");
        assert_eq!(set_ok("store = { path = \"/a\", x = 1 }\n", "/b"), "store = { path = \"/b\", x = 1 }\n");
    }

    #[test]
    fn set_inserts_into_an_existing_store_table() {
        assert_eq!(set_ok("[store]  # mine\nother = 2\n[next]\n", "/s"), "[store]  # mine\npath = \"/s\"\nother = 2\n[next]\n");
        assert_eq!(set_ok("[store]", "/s"), "[store]\npath = \"/s\"\n");
        assert_eq!(set_ok("store.other = 1\n[t]\n", "/s"), "store.other = 1\nstore.path = \"/s\"\n[t]\n");
        assert_eq!(set_ok("[store.sub]\nx = 1\n", "/s"), "[store.sub]\nx = 1\n[store]\npath = \"/s\"\n");
        assert_eq!(set_ok("store = {}\n", "/s"), "store = { path = \"/s\" }\n");
        assert_eq!(set_ok("store = { x = 1 }\n", "/s"), "store = { path = \"/s\", x = 1 }\n");
    }

    #[test]
    fn set_quotes_any_path() {
        for value in ["C:\\forge\\store", "/it's here", "/a\"b", "/tab\there", "/naïve"] {
            let out = set_ok("", value);
            assert_eq!(store_path_value(&parse(&out).unwrap()).unwrap().as_deref(), Some(value), "{out}");
        }
        assert_eq!(set_ok("", "C:\\s"), "[store]\npath = 'C:\\s'\n");
    }

    #[test]
    fn set_refuses_what_is_not_a_table_or_not_toml() {
        assert!(set_store_path("store = 5\n", "/s").unwrap_err().contains("not a table"));
        assert!(set_store_path("[[store]]\n", "/s").unwrap_err().contains("not a table"));
        assert!(set_store_path("[store.path]\n", "/s").unwrap_err().contains("not a string"));
        assert!(set_store_path("[store\n", "/s").unwrap_err().starts_with("line 1: "));
    }

    #[test]
    fn unset_removes_the_line_and_an_emptied_table() {
        assert_eq!(unset_ok("[store]\npath = \"/s\"\n"), "");
        let text = "top = 1\n\n[other]\nk = 2 # c\n";
        assert_eq!(unset_ok(&set_ok(text, "/s")), text);
        assert_eq!(unset_ok("[store]\npath = \"/s\"  # c\nother = 1\n"), "[store]\nother = 1\n");
        assert_eq!(unset_ok("[store]\npath = \"/s\"\n\n[next]\nx = 1\n"), "[next]\nx = 1\n");
        assert_eq!(unset_ok("a = 1\nstore.path = \"/s\"\nb = 2\n"), "a = 1\nb = 2\n");
        assert_eq!(unset_ok("[store]\n# keep this note\npath = \"/s\"\n"), "[store]\n# keep this note\n");
        assert_eq!(unset_ok("[store]\npath = \"/s\"\n[store.sub]\nx = 1\n"), "[store]\n[store.sub]\nx = 1\n");
    }

    #[test]
    fn unset_without_a_path_changes_nothing() {
        for text in ["", "a = 1\n", "[store]\nother = 1\n"] {
            assert_eq!(unset_store_path(text).unwrap(), None, "{text}");
        }
        assert!(unset_store_path("store = { path = \"/s\" }\n").unwrap_err().contains("by hand"));
        assert!(unset_store_path("[x\n").is_err());
    }

    #[test]
    fn paths_expand_home_and_resolve_against_the_base() {
        let (base, home) = (Path::new("/projects"), Some(Path::new("/home/me")));
        assert_eq!(expand_path("~/s", base, home), PathBuf::from("/home/me/s"));
        assert_eq!(expand_path("~", base, home), PathBuf::from("/home/me"));
        assert_eq!(expand_path(".forge-store", base, home), PathBuf::from("/projects/.forge-store"));
        assert_eq!(expand_path("../s", base, home), PathBuf::from("/projects/../s"));
        assert_eq!(expand_path("/abs", base, home), PathBuf::from("/abs"));
        assert_eq!(expand_path("~other/s", base, home), PathBuf::from("/projects/~other/s"));
    }

    #[test]
    fn read_store_path_reports_bad_files() {
        let dir = store::test_dir("store-config-read");
        let file = dir.join(FILE_NAME);
        assert_eq!(read_store_path(&file, &dir, None), Ok(None));
        fs::write(&file, "[store]\npath = \"s\"\n").unwrap();
        assert_eq!(read_store_path(&file, &dir, None), Ok(Some(dir.join("s"))));
        for (text, why) in [("[store\npath = 1", "line 1"), ("[store]\npath = 1\n", "not a string"), ("[store]\npath = \"\"\n", "empty")] {
            fs::write(&file, text).unwrap();
            assert!(read_store_path(&file, &dir, None).unwrap_err().contains(why), "{text}");
        }
        fs::remove_file(&file).unwrap();
        fs::create_dir(&file).unwrap();
        assert!(read_store_path(&file, &dir, None).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn set_and_unset_write_files_in_place() {
        let dir = store::test_dir("store-config-files");
        let file = project_file(&dir);
        set(&file, "/s", false).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "[store]\npath = \"/s\"\n");
        fs::write(&file, "# team settings\n[store]\npath = \"/s\"\n[build]\njobs = 4\n").unwrap();
        set(&file, "/t", false).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "# team settings\n[store]\npath = \"/t\"\n[build]\njobs = 4\n");
        assert!(set(&file, "", false).is_err());
        assert_eq!(unset(&file), Ok(true));
        assert_eq!(fs::read_to_string(&file).unwrap(), "# team settings\n[build]\njobs = 4\n");
        assert_eq!(unset(&file), Ok(false));
        fs::write(&file, "[store]\npath = \"/s\"\n").unwrap();
        assert_eq!(unset(&file), Ok(true));
        assert!(!file.exists());
        assert_eq!(unset(&file), Ok(false));
        // No temporary file is left beside it.
        assert_eq!(fs::read_dir(file.parent().unwrap()).unwrap().count(), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn set_keeps_modes_and_never_writes_through_a_link() {
        use std::os::unix::fs::PermissionsExt;
        let dir = store::test_dir("store-config-modes");
        let global = dir.join("home").join(FILE_NAME);
        set(&global, "/s", true).unwrap();
        assert_eq!(fs::metadata(&global).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(global.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
        let shared = dir.join("shared.toml");
        fs::write(&shared, "a = 1\n").unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o640)).unwrap();
        set(&shared, "/s", false).unwrap();
        assert_eq!(fs::metadata(&shared).unwrap().permissions().mode() & 0o777, 0o640);
        let link = dir.join("link.toml");
        std::os::unix::fs::symlink(&shared, &link).unwrap();
        assert!(set(&link, "/t", false).unwrap_err().contains("symbolic link"));
        assert!(unset(&link).unwrap_err().contains("symbolic link"));
        assert!(fs::read_to_string(&shared).unwrap().contains("\"/s\""));
        fs::remove_dir_all(dir).unwrap();
    }
}
