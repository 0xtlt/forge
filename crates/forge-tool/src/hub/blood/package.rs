//! Read just the literal fields needed for staging. Keep byte ranges into the
//! original manifest so unrelated fields, comments and quoted text survive.
use super::{
    Result, skip_block, skip_ident, skip_string, skip_ws_and_comments, valid_relative_src,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::Range;
use std::path::PathBuf;

#[derive(Clone, Copy)]
struct Value<'a> {
    tag: &'a str,
    start: usize,
    body: usize,
    end: usize,
}

struct Field<'a> {
    span: Range<usize>,
    value: Value<'a>,
}

type Fields<'a> = BTreeMap<&'a str, Field<'a>>;

fn after_item(bytes: &[u8], end: usize) -> usize {
    let next = skip_ws_and_comments(bytes, end);
    if bytes.get(next) == Some(&b',') {
        next + 1
    } else {
        end
    }
}

fn value(text: &str, start: usize) -> Result<Value<'_>> {
    let bytes = text.as_bytes();
    let mut body = start;
    let mut tag = "";
    // A variant may be written as .Path or DepSource.Path.
    loop {
        if bytes.get(body) == Some(&b'.') {
            body = skip_ws_and_comments(bytes, body + 1);
        }
        let end = skip_ident(bytes, body);
        if end == body {
            break;
        }
        tag = &text[body..end];
        body = skip_ws_and_comments(bytes, end);
        if bytes.get(body) != Some(&b'.') {
            break;
        }
    }
    let end = match bytes.get(body) {
        Some(b'"') if tag.is_empty() || (tag == "r" && body == start + 1) => {
            skip_string(bytes, body)
        }
        Some(b'[' | b'{') => skip_block(bytes, body),
        _ if !tag.is_empty() => body,
        _ => return Err(format!("expected a Blood manifest literal at byte {start}").into()),
    };
    Ok(Value {
        tag,
        start,
        body,
        end,
    })
}

impl<'a> Value<'a> {
    fn fields(self, text: &'a str, tag: &str) -> Result<Fields<'a>> {
        let bytes = text.as_bytes();
        if self.tag != tag || bytes.get(self.body) != Some(&b'{') {
            return Err(format!("expected `{tag} {{ ... }}` in Blood manifest").into());
        }
        let mut fields = BTreeMap::new();
        let mut i = skip_ws_and_comments(bytes, self.body + 1);
        while bytes.get(i) != Some(&b'}') {
            let end = skip_ident(bytes, i);
            let colon = skip_ws_and_comments(bytes, end);
            if i == end || bytes.get(colon) != Some(&b':') {
                return Err(format!("expected a field in `{tag}` at byte {i}").into());
            }
            let name = &text[i..end];
            let value = value(text, skip_ws_and_comments(bytes, colon + 1))?;
            let next = after_item(bytes, value.end);
            if fields
                .insert(
                    name,
                    Field {
                        span: i..next,
                        value,
                    },
                )
                .is_some()
            {
                return Err(format!("duplicate `{name}` in Blood `{tag}`").into());
            }
            i = skip_ws_and_comments(bytes, next);
        }
        Ok(fields)
    }

    fn items(self, text: &'a str) -> Result<Vec<Value<'a>>> {
        let bytes = text.as_bytes();
        if bytes.get(self.body) != Some(&b'[') {
            return Err(format!("expected a list in Blood manifest at byte {}", self.start).into());
        }
        let mut items = Vec::new();
        let mut i = skip_ws_and_comments(bytes, self.body + 1);
        while bytes.get(i) != Some(&b']') {
            let item = value(text, i)?;
            items.push(item);
            i = skip_ws_and_comments(bytes, after_item(bytes, item.end));
        }
        Ok(items)
    }

    fn string(self, text: &str) -> Result<String> {
        let literal = &text[self.start..self.end];
        let raw = literal.starts_with('r');
        let inner = literal
            .strip_prefix(if raw { "r\"" } else { "\"" })
            .and_then(|s| s.strip_suffix('"'))
            .ok_or("expected a quoted Blood manifest string")?;
        if raw {
            return Ok(inner.to_owned());
        }
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            out.push(match c {
                '\\' => match chars.next() {
                    Some(c @ ('"' | '\\' | '$')) => c,
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    _ => {
                        return Err(format!(
                            "unsupported escape in Blood manifest string {literal}"
                        )
                        .into());
                    }
                },
                '$' if chars.as_str().starts_with(['{', '_'])
                    || chars.as_str().starts_with(|c: char| c.is_alphabetic()) =>
                {
                    return Err("interpolated strings are not allowed in Blood manifests".into());
                }
                _ => c,
            });
        }
        Ok(out)
    }
}

fn grants(text: &str, fields: &Fields<'_>) -> Result<Vec<String>> {
    let Some(field) = fields.get("grants") else {
        return Ok(Vec::new());
    };
    Ok(field
        .value
        .items(text)?
        .iter()
        .map(|g| text[g.start..g.end].to_owned())
        .collect())
}

// A caller must cover the package's own caps and the caps on its direct
// production edges. Test dependencies and transitive grants are separate.
fn add_caps(text: &str, fields: &Fields<'_>, caps: &mut BTreeSet<String>) -> Result<()> {
    if let Some(field) = fields.get("caps") {
        for item in field.value.items(text)? {
            if item.tag.is_empty() {
                return Err("expected a Blood capability".into());
            }
            caps.insert(format!(".{}", item.tag));
        }
    }
    Ok(())
}

pub(super) fn workspace(text: &str) -> Result<(Vec<String>, Vec<String>)> {
    let root = value(text, skip_ws_and_comments(text.as_bytes(), 0))?;
    let fields = root.fields(text, "Workspace")?;
    let members = fields
        .get("members")
        .ok_or("missing `members` in workspace.blood")?
        .value
        .items(text)?
        .iter()
        .map(|v| v.string(text))
        .collect::<Result<_>>()?;
    Ok((members, grants(text, &fields)?))
}

// Looking up a workspace member does not make every sibling a staticlib.
// In particular, unrelated tools may have their own native linker options.
pub(super) fn package_info(text: &str) -> Result<(String, Vec<String>)> {
    let root = value(text, skip_ws_and_comments(text.as_bytes(), 0))?;
    let fields = root.fields(text, "Package")?;
    let name = fields
        .get("name")
        .ok_or("missing `name` field in package.blood")?;
    Ok((name.value.string(text)?, grants(text, &fields)?))
}

#[derive(Debug)]
pub(super) enum LocalDep {
    Path { path: String, span: Range<usize> },
    Workspace(String),
}

#[derive(Debug)]
pub(super) struct PackageManifest {
    pub name: String,
    pub src: PathBuf,
    pub entry: Option<String>,
    pub deps_bracket: Option<usize>,
    pub external_inputs: bool,
    pub c_sources: Vec<PathBuf>,
    pub include_dirs: Vec<PathBuf>,
    pub local: Vec<LocalDep>,
    pub grants: Vec<String>,
    pub bridge_caps: Vec<String>,
    entry_span: Option<Range<usize>>,
    grants_span: Option<Range<usize>>,
    close_brace: usize,
}

pub(super) fn parse_manifest(text: &str) -> Result<PackageManifest> {
    let root = value(text, skip_ws_and_comments(text.as_bytes(), 0))?;
    let fields = root.fields(text, "Package")?;
    let string = |key| fields.get(key).map(|f| f.value.string(text)).transpose();
    let name = string("name")?.ok_or("missing `name` field in package.blood")?;
    let mut external_inputs = ["ffi", "unloaded", "batches", "toolchain", "grants"]
        .iter()
        .any(|key| fields.contains_key(key));
    let mut local = Vec::new();
    let mut caps = BTreeSet::new();
    add_caps(text, &fields, &mut caps)?;
    for key in ["deps", "test_deps"] {
        let Some(deps) = fields.get(key) else {
            continue;
        };
        for item in deps.value.items(text)? {
            external_inputs = true;
            let dep = item.fields(text, "Dep")?;
            if key == "deps" {
                add_caps(text, &dep, &mut caps)?;
            }
            match dep.get("source").map(|f| f.value) {
                Some(source @ Value { tag: "Path", .. }) => {
                    let path_fields = source.fields(text, "Path")?;
                    let literal = path_fields
                        .get("path")
                        .ok_or("missing `path` in Blood .Path dependency")?
                        .value;
                    local.push(LocalDep::Path {
                        path: literal.string(text)?,
                        span: literal.start..literal.end,
                    });
                }
                None
                | Some(Value {
                    tag: "Workspace", ..
                }) => {
                    let name = dep
                        .get("name")
                        .ok_or("missing `name` in Blood dependency")?
                        .value
                        .string(text)?;
                    if name != "std" && key == "deps" {
                        local.push(LocalDep::Workspace(name));
                    }
                }
                Some(Value {
                    tag: "Blood" | "Git",
                    ..
                }) => {}
                Some(source) => {
                    return Err(
                        format!("unsupported Blood dependency source `{}`", source.tag).into(),
                    );
                }
            }
        }
    }
    let mut c_sources = Vec::new();
    let mut include_dirs = Vec::new();
    if let Some(ffi) = fields.get("ffi") {
        let ffi = ffi.value.fields(text, "Ffi")?;
        for key in ["common", std::env::consts::OS] {
            let Some(link) = ffi.get(key) else { continue };
            let fields = link.value.fields(text, "Link")?;
            for key in ["lib_dirs", "libs", "frameworks", "ld_flags"] {
                if let Some(field) = fields.get(key)
                    && !field.value.items(text)?.is_empty()
                {
                    return Err(format!(
                        "Blood staticlib cannot embed `{key}` in a mixed Hub module"
                    )
                    .into());
                }
            }
            for (key, paths) in [
                ("c_sources", &mut c_sources),
                ("include_dirs", &mut include_dirs),
            ] {
                if let Some(field) = fields.get(key) {
                    for item in field.value.items(text)? {
                        let path = item.string(text)?;
                        paths.push(valid_relative_src(&path).map_err(|_| {
                            format!("Blood `{key}` path {path:?} must stay inside the package")
                        })?);
                    }
                }
            }
        }
    }
    Ok(PackageManifest {
        name,
        src: valid_relative_src(string("src")?.as_deref().unwrap_or("."))?,
        entry: string("entry")?,
        deps_bracket: fields.get("deps").map(|f| f.value.body),
        external_inputs,
        c_sources,
        include_dirs,
        local,
        grants: grants(text, &fields)?,
        bridge_caps: caps.into_iter().collect(),
        entry_span: fields.get("entry").map(|f| f.span.clone()),
        grants_span: fields.get("grants").map(|f| f.span.clone()),
        close_brace: root.end - 1,
    })
}

pub(super) fn rewrite_user_manifest(
    text: &str,
    parsed: &PackageManifest,
    injected_deps: &[String],
    strip_entry: bool,
    mut edits: Vec<(Range<usize>, String)>,
) -> String {
    if strip_entry && let Some(span) = &parsed.entry_span {
        edits.push((span.clone(), String::new()));
    }
    if let Some(span) = &parsed.grants_span {
        edits.push((span.clone(), String::new()));
    }
    if !injected_deps.is_empty() {
        let mut snippet = String::new();
        for dep in injected_deps {
            writeln!(snippet, "        {dep}").unwrap();
        }
        if let Some(bracket) = parsed.deps_bracket {
            let at = bracket + 1;
            edits.push((at..at, format!("\n{snippet}")));
        } else {
            let at = parsed.close_brace;
            edits.push((at..at, format!("\n    deps: [\n{snippet}    ]\n")));
        }
    }
    edits.sort_by_key(|(span, _)| std::cmp::Reverse(span.start));
    let mut out = text.to_owned();
    for (span, replacement) in edits {
        out.replace_range(span, &replacement);
    }
    out
}
