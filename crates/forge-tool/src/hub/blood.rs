//! Mixed Blood modules in Forge Hub: stages a private Blood workspace per
//! module, compiles `hub_bridge` through `forge blood --emit staticlib`,
//! and verifies exported symbols and runtime isolation (`--rt-prefix`).
use super::cache::write;
use super::*;
use crate::{hash, ir_front_end};
use std::fmt::Write as _;

/// A Blood module with no Hub dependencies, exports or Blood-specific Hub
/// options stays on the standalone `forge blood build` executable fast-path.
pub(super) fn is_standalone(project: &Project, plan: &Plan) -> bool {
    plan.product.kind == "bin"
        && plan.product.entry.as_ref().is_some_and(|e| {
            let m = &project.modules[e];
            m.lang == "blood"
                && m.deps.is_empty()
                && m.exports.is_none()
                && m.iface.is_none()
                && m.rt_prefix.is_none()
                && m.namespace.is_none()
        })
}

/// Blood `--emit staticlib` is supported on macOS arm64 and Linux x86_64/arm64.
pub(super) fn supported_staticlib_host() -> bool {
    cfg!(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))
}

/// Matches Blood v0.0.28's `cli_parse.blood` `--rt-prefix` validation rules:
/// ASCII letter start, `[A-Za-z0-9_]*`, no trailing `_`, `<= 32` bytes, not `"blood"`.
pub(super) fn valid_rt_prefix(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 32
        && s != "blood"
        && bytes[0].is_ascii_alphabetic()
        && !bytes.ends_with(b"_")
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
}

pub(super) fn valid_namespace(s: &str) -> bool {
    !s.is_empty()
        && s.split('.').all(|seg| {
            let bytes = seg.as_bytes();
            !bytes.is_empty()
                && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
        })
}

/// Deterministic, unique runtime prefix scoped to `(hub.package, hub.major, module)`.
/// Always obeys `valid_rt_prefix` so even two separate Hub `staticlib` targets
/// containing Blood modules never collide when linked into the same program.
pub(super) fn rt_prefix(project: &Project, module: &str) -> String {
    if let Some(explicit) = project.modules[module].rt_prefix.as_deref() {
        return explicit.to_owned();
    }
    let mut h = Hasher::derive_key("forge hub blood rt_prefix v1");
    h.field(&project.hub.package);
    h.field(project.hub.major.to_le_bytes());
    h.field(module);
    let tag = &h.hex()[..12];
    let candidate = format!("fh1_b_{module}_{tag}");
    if valid_rt_prefix(&candidate) {
        candidate
    } else {
        format!("fh1_b_{tag}")
    }
}

pub(super) fn blood_program() -> PathBuf {
    let asked = env::var("FORGE_BLOOD_BIN")
        .ok()
        .filter(|v| !v.trim().is_empty());
    ir_front_end::program("blood", asked.as_deref())
}

/// Fingerprint the Blood compiler binary and its adjacent `std-store` for the
/// outer Hub cache. Returns `false` if an external or dynamic std-store override
/// is active so `hub/cache.rs` falls back conservatively to `forge blood`'s own cache.
pub(super) fn toolchain_identity(blood: &Path, h: &mut Hasher) -> bool {
    if env::var_os("BLOOD_STD_STORE").is_some_and(|v| !v.is_empty()) {
        return false;
    }
    let Some(driver_digest) = ir_front_end::program_digest(blood) else {
        return false;
    };
    let Ok(resolved) = blood.canonicalize() else {
        return false;
    };
    for candidate in [blood, resolved.as_path()] {
        let Some(parent) = candidate.parent() else {
            return false;
        };
        if parent.join("std-store.current").exists()
            || parent.join("../share/blood/std-store.current").exists()
        {
            return false;
        }
    }
    let std_store = resolved.with_file_name("std-store");
    let sysroot = std_store.join("sysroot.k2");
    if !fs::symlink_metadata(&sysroot).is_ok_and(|m| m.is_file()) {
        return false;
    }
    h.field("forge hub blood toolchain v1");
    h.field(blood.as_os_str().as_encoded_bytes());
    h.field(&driver_digest);
    hash_dir_tree(&std_store, &std_store, h, 8)
}

fn hash_dir_tree(root: &Path, dir: &Path, h: &mut Hasher, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    let mut entries = Vec::new();
    for entry in rd {
        let Ok(entry) = entry else {
            return false;
        };
        entries.push(entry.path());
    }
    entries.sort_unstable();
    for path in entries {
        let Ok(meta) = fs::symlink_metadata(&path) else {
            return false;
        };
        let Ok(rel) = path.strip_prefix(root) else {
            return false;
        };
        if meta.is_dir() {
            h.field("dir");
            h.field(rel.as_os_str().as_encoded_bytes());
            if !hash_dir_tree(root, &path, h, depth - 1) {
                return false;
            }
        } else if meta.is_file() {
            let Ok(bytes) = fs::read(&path) else {
                return false;
            };
            h.field("file");
            h.field(rel.as_os_str().as_encoded_bytes());
            h.field(hash::hex_of(&bytes));
        } else {
            return false;
        }
    }
    true
}

pub(super) struct Staged {
    pub workspace_dir: PathBuf,
    pub rt_prefix: String,
    pub files: Vec<PathBuf>,
    pub cacheable: bool,
    pub expected_symbols: Vec<String>,
    pub relay_source: Option<String>,
    pub entry_source: Option<String>,
}

#[derive(Debug)]
struct PackageManifest {
    name: String,
    src: String,
    entry: Option<String>,
    deps_bracket: Option<usize>,
    entry_span: Option<(usize, usize)>,
    close_brace: usize,
    external_inputs: bool,
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else {
            break;
        }
    }
    i
}

fn read_string(text: &str, i: usize) -> Result<(String, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(i) != Some(&b'"') {
        return Err("expected string literal in package.blood".into());
    }
    let mut out = String::new();
    let mut j = i + 1;
    while j < bytes.len() {
        match bytes[j] {
            b'"' => return Ok((out, j + 1)),
            b'\\' => {
                j += 1;
                let esc = *bytes.get(j).ok_or("unterminated escape in package.blood")?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
                j += 1;
            }
            _ => {
                let ch = text[j..].chars().next().unwrap();
                out.push(ch);
                j += ch.len_utf8();
            }
        }
    }
    Err("unterminated string literal in package.blood".into())
}

fn skip_string(bytes: &[u8], i: usize) -> usize {
    let mut j = i + 1;
    while j < bytes.len() {
        if bytes[j] == b'\\' {
            j += 2;
        } else if bytes[j] == b'"' {
            return j + 1;
        } else {
            j += 1;
        }
    }
    bytes.len()
}

/// Skip a single-quoted character literal (e.g. `'{'`, `'\"'`, `'\\'`, `'\u{7f}'`)
/// when present at `i`. Returns `i + 1` if no closing quote is found on the line.
fn skip_char(bytes: &[u8], i: usize) -> usize {
    let mut j = i + 1;
    if bytes.get(j) == Some(&b'\\') {
        j += 2;
        while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' {
            j += 1;
        }
        return if bytes.get(j) == Some(&b'\'') {
            j + 1
        } else {
            i + 1
        };
    }
    while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' {
        j += 1;
    }
    if bytes.get(j) == Some(&b'\'') {
        j + 1
    } else {
        i + 1
    }
}

/// Skip a balanced `{ ... }` block starting at `i` (where `bytes[i] == b'{'`),
/// ignoring comments, strings, and char literals.
fn skip_braced_block(bytes: &[u8], i: usize) -> usize {
    debug_assert_eq!(bytes.get(i), Some(&b'{'));
    let mut k = i + 1;
    let mut depth = 1usize;
    while k < bytes.len() && depth > 0 {
        k = skip_ws_and_comments(bytes, k);
        if k >= bytes.len() {
            break;
        }
        match bytes[k] {
            b'"' => k = skip_string(bytes, k),
            b'\'' => k = skip_char(bytes, k),
            b'{' => {
                depth += 1;
                k += 1;
            }
            b'}' => {
                depth -= 1;
                k += 1;
            }
            _ => k += 1,
        }
    }
    k
}

/// Validate a `package.blood` `src` path so staging can never escape `orig_dir`
/// or `gen/<mod>/user/`. Only `.` and normal relative path components are allowed.
fn valid_relative_src(src: &str) -> Result<PathBuf> {
    use std::path::Component;
    if src.is_empty() {
        return Err("empty `src` path in package.blood".into());
    }
    let path = Path::new(src);
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::RootDir | Component::Prefix(_) | Component::ParentDir => {
                return Err(format!(
                    "package.blood `src` path {src:?} must stay relative inside the package directory"
                )
                .into());
            }
        }
    }
    Ok(clean)
}

/// True iff `path` lies strictly inside `dir` with only normal relative components
/// (preventing non-normalized `dir/user/../../outside` from passing `starts_with`).
fn is_contained_normal_path(dir: &Path, path: &Path) -> bool {
    use std::path::Component;
    let Ok(rel) = path.strip_prefix(dir) else {
        return false;
    };
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            _ => return false,
        }
    }
    has_normal
}

fn skip_ident(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i
}

fn parse_manifest(text: &str) -> Result<PackageManifest> {
    let bytes = text.as_bytes();
    let mut i = skip_ws_and_comments(bytes, 0);
    let kw_end = skip_ident(bytes, i);
    if &text[i..kw_end] != "Package" {
        return Err("package.blood must begin with `Package { ... }`".into());
    }
    i = skip_ws_and_comments(bytes, kw_end);
    if bytes.get(i) != Some(&b'{') {
        return Err("expected `{` after `Package` in package.blood".into());
    }
    i += 1;

    let mut name = None;
    let mut src = None;
    let mut entry = None;
    let mut deps_bracket = None;
    let mut entry_span = None;
    let mut external_inputs = false;
    let mut depth = 1usize;

    while i < bytes.len() {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'"' => i = skip_string(bytes, i),
            b'{' | b'[' | b'(' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' | b')' => {
                depth -= 1;
                if depth == 0 && bytes[i] == b'}' {
                    let name = name.ok_or("missing `name` field in package.blood")?;
                    return Ok(PackageManifest {
                        name,
                        src: src.unwrap_or_else(|| ".".into()),
                        entry,
                        deps_bracket,
                        entry_span,
                        close_brace: i,
                        external_inputs,
                    });
                }
                i += 1;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                let end = skip_ident(bytes, i);
                let ident = &text[start..end];
                let after = skip_ws_and_comments(bytes, end);
                if bytes.get(after) == Some(&b':') {
                    let val_start = skip_ws_and_comments(bytes, after + 1);
                    if depth == 1 {
                        match ident {
                            "name" => {
                                let (val, next) = read_string(text, val_start)?;
                                name = Some(val);
                                i = next;
                                continue;
                            }
                            "src" => {
                                let (val, next) = read_string(text, val_start)?;
                                src = Some(val);
                                i = next;
                                continue;
                            }
                            "entry" => {
                                let (val, next) = read_string(text, val_start)?;
                                entry = Some(val);
                                let mut span_end = next;
                                let after_val = skip_ws_and_comments(bytes, span_end);
                                if bytes.get(after_val) == Some(&b',') {
                                    span_end = after_val + 1;
                                }
                                entry_span = Some((start, span_end));
                                i = next;
                                continue;
                            }
                            "deps" => {
                                if bytes.get(val_start) == Some(&b'[') {
                                    deps_bracket = Some(val_start);
                                    // Non-empty user deps mean external or workspace deps may exist.
                                    let inside = skip_ws_and_comments(bytes, val_start + 1);
                                    if bytes.get(inside) != Some(&b']') {
                                        external_inputs = true;
                                    }
                                    depth += 1;
                                    i = val_start + 1;
                                    continue;
                                }
                            }
                            "ffi" | "unloaded" | "batches" | "toolchain" | "grants" => {
                                external_inputs = true;
                            }
                            _ => {}
                        }
                    } else if matches!(
                        ident,
                        "source" | "c_sources" | "include_dirs" | "lib_dirs" | "archives"
                    ) {
                        external_inputs = true;
                    }
                }
                i = end;
            }
            _ => i += 1,
        }
    }
    Err("unterminated `Package { ... }` in package.blood".into())
}

/// Produce the staged `user/package.blood` with Hub dependency packages injected
/// and (for mixed Blood `bin`) the `entry:` field removed so Blood does not look
/// for the renamed `main` symbol.
fn rewrite_user_manifest(
    text: &str,
    parsed: &PackageManifest,
    injected_deps: &[(String, bool)],
    strip_entry: bool,
) -> String {
    let mut deps_snippet = String::new();
    for (pkg, allow_ffi) in injected_deps {
        if *allow_ffi {
            writeln!(
                deps_snippet,
                "        Dep {{ name: {pkg:?}, allow_ffi: true }}"
            )
            .unwrap();
        } else {
            writeln!(deps_snippet, "        Dep {{ name: {pkg:?} }}").unwrap();
        }
    }

    // Collect non-overlapping byte edits and apply from back to front so offsets stay valid.
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    if strip_entry && let Some((s, e)) = parsed.entry_span {
        edits.push((s, e, String::new()));
    }
    if !deps_snippet.is_empty() {
        if let Some(bracket) = parsed.deps_bracket {
            edits.push((bracket + 1, bracket + 1, format!("\n{deps_snippet}")));
        } else {
            edits.push((
                parsed.close_brace,
                parsed.close_brace,
                format!("\n    deps: [\n{deps_snippet}    ]\n"),
            ));
        }
    }
    edits.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut out = text.to_owned();
    for (s, e, replacement) in edits {
        out.replace_range(s..e, &replacement);
    }
    out
}

/// Extract the `namespace <a.b.c>` declaration of a Blood source file (if any).
fn file_namespace(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let i = skip_ws_and_comments(bytes, 0);
    let end = skip_ident(bytes, i);
    if &text[i..end] != "namespace" {
        return None;
    }
    let mut j = skip_ws_and_comments(bytes, end);
    let mut ns = String::new();
    loop {
        let seg_end = skip_ident(bytes, j);
        if seg_end == j {
            break;
        }
        if !ns.is_empty() {
            ns.push('.');
        }
        ns.push_str(&text[j..seg_end]);
        j = seg_end;
        if bytes.get(j) == Some(&b'.') {
            j += 1;
        } else {
            break;
        }
    }
    (!ns.is_empty()).then_some(ns)
}

/// Locate a top-level `fn main(...)` definition in a Blood source file, rename it
/// to `pub fn fh1_entry_main(...)`, and determine whether it returns `u8` or `()`.
fn rewrite_entry_main(text: &str) -> Result<Option<(String, bool)>> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut found: Option<(usize, usize, bool)> = None;
    let mut saw_pub = false;
    let mut saw_priv = false;

    while i < bytes.len() {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'"' => {
                i = skip_string(bytes, i);
                saw_pub = false;
                saw_priv = false;
            }
            b'\'' => {
                i = skip_char(bytes, i);
                saw_pub = false;
                saw_priv = false;
            }
            b'{' | b'(' | b'[' => {
                depth += 1;
                i += 1;
                saw_pub = false;
                saw_priv = false;
            }
            b'}' | b')' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
                saw_pub = false;
                saw_priv = false;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                let end = skip_ident(bytes, i);
                let word = &text[start..end];
                if depth == 0 {
                    if word == "pub" {
                        saw_pub = true;
                        saw_priv = false;
                        i = end;
                        continue;
                    }
                    if word == "priv" {
                        saw_priv = true;
                        saw_pub = false;
                        i = end;
                        continue;
                    }
                    if word == "fn" && !saw_priv {
                        let name_start = skip_ws_and_comments(bytes, end);
                        let name_end = skip_ident(bytes, name_start);
                        if &text[name_start..name_end] == "main" {
                            let after_name = skip_ws_and_comments(bytes, name_end);
                            if bytes.get(after_name) == Some(&b'(') {
                                // Scan parameter list to matching `)`
                                let mut k = after_name + 1;
                                let mut pdepth = 1usize;
                                while k < bytes.len() && pdepth > 0 {
                                    k = skip_ws_and_comments(bytes, k);
                                    if k >= bytes.len() {
                                        break;
                                    }
                                    match bytes[k] {
                                        b'"' => k = skip_string(bytes, k),
                                        b'\'' => k = skip_char(bytes, k),
                                        b'(' => {
                                            pdepth += 1;
                                            k += 1;
                                        }
                                        b')' => {
                                            pdepth -= 1;
                                            k += 1;
                                        }
                                        _ => k += 1,
                                    }
                                }
                                // Scan header up to `{` for return type and `fails`
                                let mut h = k;
                                let mut returns_u8 = false;
                                while h < bytes.len() {
                                    h = skip_ws_and_comments(bytes, h);
                                    if h >= bytes.len() || bytes[h] == b'{' {
                                        break;
                                    }
                                    if bytes[h] == b'-' && bytes.get(h + 1) == Some(&b'>') {
                                        let ret_start = skip_ws_and_comments(bytes, h + 2);
                                        if bytes.get(ret_start) == Some(&b'(') {
                                            let next = skip_ws_and_comments(bytes, ret_start + 1);
                                            if bytes.get(next) == Some(&b')') {
                                                returns_u8 = false;
                                                h = next + 1;
                                                continue;
                                            }
                                            return Err(
                                                "mixed Blood bin `main` must return `()` or `u8`"
                                                    .into(),
                                            );
                                        }
                                        let ret_end = skip_ident(bytes, ret_start);
                                        match &text[ret_start..ret_end] {
                                            "u8" => returns_u8 = true,
                                            other => {
                                                return Err(format!(
                                                    "mixed Blood bin `main` must return `()` or `u8`, found `{other}`"
                                                )
                                                .into());
                                            }
                                        }
                                        h = ret_end;
                                        continue;
                                    }
                                    if bytes[h].is_ascii_alphabetic() || bytes[h] == b'_' {
                                        let w_end = skip_ident(bytes, h);
                                        match &text[h..w_end] {
                                            "fails" => {
                                                return Err(
                                                    "mixed Blood bin `main` cannot declare `fails { ... }`; handle errors inside `main` and return `u8`"
                                                        .into(),
                                                );
                                            }
                                            "needs" => {
                                                let brace = skip_ws_and_comments(bytes, w_end);
                                                if bytes.get(brace) == Some(&b'{') {
                                                    h = skip_braced_block(bytes, brace);
                                                } else {
                                                    h = w_end;
                                                }
                                                continue;
                                            }
                                            _ => {
                                                h = w_end;
                                                continue;
                                            }
                                        }
                                    }
                                    if bytes[h] == b'"' {
                                        h = skip_string(bytes, h);
                                        continue;
                                    }
                                    if bytes[h] == b'\'' {
                                        h = skip_char(bytes, h);
                                        continue;
                                    }
                                    h += 1;
                                }
                                if found.is_some() {
                                    return Err(
                                        "multiple `main` functions in Blood entry namespace".into(),
                                    );
                                }
                                // Keep `pub` if already present, otherwise prepend `pub ` before `fn`.
                                let replace_start = if saw_pub { name_start } else { start };
                                found = Some((replace_start, name_end, returns_u8));
                                i = h;
                                saw_pub = false;
                                saw_priv = false;
                                continue;
                            }
                        }
                    }
                }
                saw_pub = false;
                saw_priv = false;
                i = end;
            }
            _ => {
                saw_pub = false;
                saw_priv = false;
                i += 1;
            }
        }
    }

    let Some((replace_start, name_end, returns_u8)) = found else {
        return Ok(None);
    };
    let mut out = text.to_owned();
    let replacement = if &text[replace_start..name_end] == "main" {
        "fh1_entry_main"
    } else {
        "pub fn fh1_entry_main"
    };
    out.replace_range(replace_start..name_end, replacement);
    Ok(Some((out, returns_u8)))
}

fn collect_blood_sources(
    root: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
    cacheable: &mut bool,
    depth: usize,
) -> Result<()> {
    if depth == 0 {
        *cacheable = false;
        return Ok(());
    }
    let mut entries = fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_unstable();
    for path in entries {
        let meta = fs::symlink_metadata(&path)?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if meta.file_type().is_symlink() {
            *cacheable = false;
            continue;
        }
        if meta.is_dir() {
            if name == ".git" || name == "target" {
                continue;
            }
            // A nested package.blood marks a separate Blood package boundary.
            if path != root && path.join("package.blood").is_file() {
                continue;
            }
            collect_blood_sources(root, &path, out, cacheable, depth - 1)?;
        } else if meta.is_file() {
            if name == "package.blood" && path.parent() == Some(root) {
                continue;
            }
            if path.extension().is_some_and(|e| e == "blood") {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn write_package_blood(
    path: &Path,
    name: &str,
    deps: &[(String, bool)],
    ffi_symbols: &[String],
) -> Result<()> {
    let mut s = format!("Package {{\n    name: {name:?}\n    src: \".\"\n");
    if !deps.is_empty() {
        s.push_str("    deps: [\n");
        for (dep, allow_ffi) in deps {
            if *allow_ffi {
                writeln!(s, "        Dep {{ name: {dep:?}, allow_ffi: true }}").unwrap();
            } else {
                writeln!(s, "        Dep {{ name: {dep:?} }}").unwrap();
            }
        }
        s.push_str("    ]\n");
    }
    if !ffi_symbols.is_empty() {
        s.push_str("    ffi: Ffi { symbols: [");
        for (idx, sym) in ffi_symbols.iter().enumerate() {
            if idx > 0 {
                s.push_str(", ");
            }
            write!(s, "{sym:?}").unwrap();
        }
        s.push_str("] }\n");
    }
    s.push_str("}\n");
    fs::create_dir_all(path.parent().unwrap())?;
    write(path, s)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage(
    project: &Project,
    plan: &Plan,
    base: &Path,
    dir: &Path,
    module: &str,
    bindings: &Bindings,
    imports: &[&Interface],
    own: Option<&Interface>,
    entry: bool,
    guard_name: Option<&str>,
) -> Result<Staged> {
    let m = &project.modules[module];
    let prefix = rt_prefix(project, module);
    let orig_manifest = base.join(m.root.as_ref().unwrap());
    let orig_dir = orig_manifest.parent().unwrap();
    let manifest_text = fs::read_to_string(&orig_manifest)?;
    let parsed =
        parse_manifest(&manifest_text).map_err(|e| format!("{}: {e}", orig_manifest.display()))?;
    if parsed.name == "hub_bridge"
        || parsed.name == "hub.exports"
        || parsed.name.starts_with("hub.")
    {
        return Err(format!(
            "{module}: Blood package name {:?} conflicts with reserved Hub package names",
            parsed.name
        )
        .into());
    }
    let user_ns = if let Some(ns) = &m.namespace {
        ns.clone()
    } else if entry
        && let Some(ent) = &parsed.entry
        && let Some((ns, _)) = ent.rsplit_once('.')
    {
        ns.to_owned()
    } else {
        parsed.name.clone()
    };
    if !valid_namespace(&user_ns) {
        return Err(format!("{module}: invalid Blood namespace {user_ns:?}").into());
    }

    let mut cacheable = !parsed.external_inputs;
    if fs::symlink_metadata(&orig_manifest)?
        .file_type()
        .is_symlink()
    {
        cacheable = false;
    }
    let clean_src =
        valid_relative_src(&parsed.src).map_err(|e| format!("{}: {e}", orig_manifest.display()))?;
    let src_root = if clean_src.as_os_str().is_empty() {
        orig_dir.to_owned()
    } else {
        orig_dir.join(&clean_src)
    };
    if fs::symlink_metadata(&src_root).is_ok_and(|m| m.file_type().is_symlink()) {
        cacheable = false;
    }
    if !src_root.is_dir() {
        return Err(format!(
            "{module}: missing Blood source directory {}",
            src_root.display()
        )
        .into());
    }
    let mut user_sources = Vec::new();
    collect_blood_sources(&src_root, &src_root, &mut user_sources, &mut cacheable, 32)?;

    // Gather all direct and transitive type-owning Hub dependency modules.
    let mut dep_mods: BTreeSet<&str> = m.deps.iter().map(String::as_str).collect();
    if let Some(i) = own {
        for dep in bindings.blood_type_deps(i) {
            dep_mods.insert(plan.interfaces.get_key_value(&dep).unwrap().0.as_str());
        }
    }
    for n in plan.order.iter().rev() {
        if dep_mods.contains(n.as_str()) {
            for dep in bindings.blood_type_deps(&plan.interfaces[n]) {
                dep_mods.insert(plan.interfaces.get_key_value(&dep).unwrap().0.as_str());
            }
        }
    }

    let mut generated_files = BTreeSet::new();
    let mut track = |path: PathBuf| -> PathBuf {
        generated_files.insert(path.clone());
        path
    };

    // 1. Stage user package sources + rewritten package.blood.
    let user_dir = dir.join("user");
    let user_src_dir = if clean_src.as_os_str().is_empty() {
        user_dir.clone()
    } else {
        user_dir.join(&clean_src)
    };
    fs::create_dir_all(&user_src_dir)?;
    let mut entry_returns_u8 = None;
    for src in &user_sources {
        let rel = src.strip_prefix(&src_root)?;
        let dest = track(user_src_dir.join(rel));
        fs::create_dir_all(dest.parent().unwrap())?;
        let text = fs::read_to_string(src)?;
        if entry {
            let ns_matches = file_namespace(&text).as_deref() == Some(user_ns.as_str());
            if ns_matches && let Some((rewritten, ret_u8)) = rewrite_entry_main(&text)? {
                if entry_returns_u8.is_some() {
                    return Err(format!(
                        "{module}: multiple `main` definitions in namespace `{user_ns}`"
                    )
                    .into());
                }
                entry_returns_u8 = Some(ret_u8);
                write(&dest, rewritten)?;
                continue;
            }
        }
        write(&dest, text)?;
    }
    if entry && entry_returns_u8.is_none() {
        return Err(format!(
            "{module}: missing `pub fn main()` or `pub fn main() -> u8` in Blood namespace `{user_ns}`"
        )
        .into());
    }
    let lock = orig_dir.join("package.lock");
    if let Ok(meta) = fs::symlink_metadata(&lock) {
        if meta.file_type().is_symlink() {
            cacheable = false;
        }
        if lock.is_file() {
            let dest = track(user_dir.join("package.lock"));
            write(&dest, fs::read(&lock)?)?;
        }
    }

    let mut user_injected_deps: Vec<(String, bool)> = Vec::new();
    if own.is_some() {
        user_injected_deps.push(("hub.exports".into(), false));
    }
    for d in &m.deps {
        let dep_iface = &plan.interfaces[d];
        user_injected_deps.push((format!("hub.{d}"), dep_iface.blood_has_service()));
    }
    let staged_user_manifest =
        rewrite_user_manifest(&manifest_text, &parsed, &user_injected_deps, entry);
    let user_manifest_path = track(user_dir.join("package.blood"));
    write(&user_manifest_path, staged_user_manifest)?;

    // 2. Generate hub_dep_<d> packages for every direct and transitive type-owning dependency.
    let mut members = vec!["user".to_owned(), "hub_bridge".to_owned()];
    for &d in &dep_mods {
        let dep_iface = &plan.interfaces[d];
        let pkg_dir_name = format!("hub_dep_{d}");
        let pkg_dir = dir.join(&pkg_dir_name);
        let type_deps: Vec<(String, bool)> = bindings
            .blood_type_deps(dep_iface)
            .into_iter()
            .map(|other| (format!("hub.{other}"), false))
            .collect();
        let ffi_syms = if dep_iface.blood_has_service() {
            dep_iface.blood_import_ffi_symbols()?
        } else {
            Vec::new()
        };
        let manifest_path = track(pkg_dir.join("package.blood"));
        write_package_blood(&manifest_path, &format!("hub.{d}"), &type_deps, &ffi_syms)?;
        let lib_path = track(pkg_dir.join("lib.blood"));
        write(&lib_path, dep_iface.blood_import(Some(bindings))?)?;
        members.push(pkg_dir_name);
    }

    // 3. Generate hub_exports package when this module exports an interface.
    if let Some(i) = own {
        let pkg_dir = dir.join("hub_exports");
        let type_deps: Vec<(String, bool)> = bindings
            .blood_type_deps(i)
            .into_iter()
            .map(|other| (format!("hub.{other}"), false))
            .collect();
        let manifest_path = track(pkg_dir.join("package.blood"));
        write_package_blood(&manifest_path, "hub.exports", &type_deps, &[])?;
        let lib_path = track(pkg_dir.join("lib.blood"));
        write(&lib_path, i.blood_exports_types(Some(bindings))?)?;
        members.push("hub_exports".into());
    }

    // 4. Generate hub_bridge package (`@export` adapters + optional entry launcher).
    let bridge_dir = dir.join("hub_bridge");
    let user_needs_ffi = m
        .deps
        .iter()
        .any(|d| plan.interfaces[d].blood_has_service())
        || parsed.external_inputs;
    let mut bridge_deps = vec![(parsed.name.clone(), user_needs_ffi)];
    if own.is_some() {
        bridge_deps.push(("hub.exports".into(), false));
    }
    for d in &m.deps {
        let dep_iface = &plan.interfaces[d];
        bridge_deps.push((format!("hub.{d}"), dep_iface.blood_has_service()));
    }
    let bridge_ffi = blood_bridge_ffi_symbols(own, entry.then_some(module))?;
    let bridge_manifest = track(bridge_dir.join("package.blood"));
    write_package_blood(&bridge_manifest, "hub_bridge", &bridge_deps, &bridge_ffi)?;

    let blood_entry = entry.then(|| BloodEntry {
        module,
        namespace: &user_ns,
        function: "fh1_entry_main",
        returns_u8: entry_returns_u8.unwrap_or(false),
    });
    let bridge_code = blood_bridge(&user_ns, own, imports, Some(bindings), blood_entry.as_ref())?;
    let bridge_lib = track(bridge_dir.join("lib.blood"));
    write(&bridge_lib, bridge_code)?;

    // 5. Generate workspace.blood.
    let mut workspace = String::from("Workspace {\n    members: [\n");
    for member in &members {
        writeln!(workspace, "        {member:?}").unwrap();
    }
    workspace.push_str("    ]\n}\n");
    let workspace_path = track(dir.join("workspace.blood"));
    write(&workspace_path, workspace)?;

    // Prune stale staged files from previous builds of this module.
    let index = dir.join("generated.json");
    if index.is_file()
        && let Ok(previous) = serde_json::from_slice::<Vec<PathBuf>>(&fs::read(&index)?)
    {
        for old in previous {
            if !generated_files.contains(&old)
                && is_contained_normal_path(dir, &old)
                && fs::symlink_metadata(&old).is_ok_and(|m| m.is_file())
            {
                let _ = fs::remove_file(&old);
                if let Some(parent) = old.parent()
                    && parent != dir
                    && is_contained_normal_path(dir, parent)
                {
                    let _ = fs::remove_dir(parent);
                }
            }
        }
    }
    write(&index, serde_json::to_vec(&generated_files)?)?;

    // 6. Prepare expected symbols and C relay / launcher sources.
    let mut expected_symbols = bridge_ffi;
    expected_symbols.push(format!("{prefix}_last_trap_code"));

    let relay_source = match own {
        Some(i) => Some(i.blood_relay(&prefix, guard_name, imports)?),
        None => None,
    };
    let entry_source = if entry {
        let entry_guard = if own.is_some() { None } else { guard_name };
        Some(blood_entry_launcher(module, &prefix, entry_guard, imports)?)
    } else {
        None
    };

    let files = generated_files.into_iter().collect();
    Ok(Staged {
        workspace_dir: dir.to_owned(),
        rt_prefix: prefix,
        files,
        cacheable,
        expected_symbols,
        relay_source,
        entry_source,
    })
}

/// Verify that a Blood staticlib archive defines every expected `@export`
/// symbol and `<rt_prefix>_last_trap_code`.
pub(super) fn verify_archive(path: &Path, expected_symbols: &[String]) -> Result<()> {
    use object::read::archive::ArchiveFile;
    let bytes = fs::read(path)?;
    let archive = ArchiveFile::parse(&*bytes)?;
    let mut defined = BTreeSet::new();
    for sym in archive
        .symbols()?
        .ok_or("missing Blood staticlib archive symbol table")?
    {
        if let Ok(name) = std::str::from_utf8(sym?.name()) {
            let canonical = if cfg!(target_os = "macos") {
                name.strip_prefix('_').unwrap_or(name)
            } else {
                name
            };
            defined.insert(canonical.to_owned());
        }
    }
    for required in expected_symbols {
        if !defined.contains(required) {
            return Err(format!(
                "missing Blood staticlib symbol {required} in {}",
                path.display()
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_prefix_validation_and_generation_follow_blood_rules() {
        assert!(valid_rt_prefix("dsp_rt"));
        assert!(valid_rt_prefix("fh1_b_dsp_0123456789ab"));
        assert!(!valid_rt_prefix("blood"));
        assert!(!valid_rt_prefix(""));
        assert!(!valid_rt_prefix("_leading"));
        assert!(!valid_rt_prefix("trailing_"));
        assert!(!valid_rt_prefix("1digit"));
        assert!(!valid_rt_prefix(&"a".repeat(33)));
        assert!(valid_rt_prefix(&"a".repeat(32)));
    }

    #[test]
    fn manifest_parser_extracts_fields_and_injects_deps() {
        let src = r#"
// Header comment
Package {
    name: "counter"
    /* block comment */
    entry: "app.main"
}
"#;
        let parsed = parse_manifest(src).unwrap();
        assert_eq!(parsed.name, "counter");
        assert_eq!(parsed.src, ".");
        assert_eq!(parsed.entry.as_deref(), Some("app.main"));
        assert!(!parsed.external_inputs);
        let rewritten = rewrite_user_manifest(
            src,
            &parsed,
            &[("hub.dsp".into(), true), ("hub.exports".into(), false)],
            true,
        );
        assert!(!rewritten.contains("entry:"));
        assert!(rewritten.contains("Dep { name: \"hub.dsp\", allow_ffi: true }"));
        assert!(rewritten.contains("Dep { name: \"hub.exports\" }"));

        let with_deps = "Package {\n    name: \"dsp\"\n    deps: [\n        Dep { name: \"json\", source: .Blood }\n    ]\n}\n";
        let parsed2 = parse_manifest(with_deps).unwrap();
        assert!(parsed2.external_inputs);
        assert!(parsed2.deps_bracket.is_some());
        let rewritten2 =
            rewrite_user_manifest(with_deps, &parsed2, &[("hub.util".into(), true)], false);
        assert!(rewritten2.contains("Dep { name: \"hub.util\", allow_ffi: true }"));
        assert!(rewritten2.contains("Dep { name: \"json\", source: .Blood }"));
    }

    #[test]
    fn entry_main_rewriter_handles_unit_u8_and_rejects_fails() {
        let unit = "namespace app\n// fn main() comment\npub fn main() needs { hub.dsp.Service } {\n    let _ = hub.dsp.gain(7)\n}\n";
        let (out, ret_u8) = rewrite_entry_main(unit).unwrap().unwrap();
        assert!(!ret_u8);
        assert!(out.contains("pub fn fh1_entry_main() needs { hub.dsp.Service }"));
        assert!(out.contains("// fn main() comment"));

        let code = "namespace app\nfn main() -> u8 {\n    0u8\n}\n";
        let (out, ret_u8) = rewrite_entry_main(code).unwrap().unwrap();
        assert!(ret_u8);
        assert!(out.contains("pub fn fh1_entry_main() -> u8"));

        let failing = "namespace app\npub fn main() -> u8 fails { std.sys.IoError } { 0u8 }\n";
        assert!(rewrite_entry_main(failing).is_err());

        let needs_then_fails = "namespace app\npub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {\n    try { std.sys.Stdio.write_out(\"hi\")? } catch { _ => {} }\n}\n";
        assert!(rewrite_entry_main(needs_then_fails).is_err());

        let ret_needs_fails = "namespace app\npub fn main() -> u8 needs { std.sys.Stdio, hub.dsp.Service } fails { std.sys.IoError } { 0u8 }\n";
        assert!(rewrite_entry_main(ret_needs_fails).is_err());

        let with_chars = "namespace app\nfn helper() -> u8 {\n    let a = '{'\n    let b = '\"'\n    let c = '\\\\'\n    let d = '\\''\n    0u8\n}\npub fn main() -> u8 needs { std.sys.Stdio } {\n    helper()\n}\n";
        let (out, ret_u8) = rewrite_entry_main(with_chars).unwrap().unwrap();
        assert!(ret_u8);
        assert!(out.contains("pub fn fh1_entry_main() -> u8 needs { std.sys.Stdio }"));
    }

    #[test]
    fn relative_src_and_containment_reject_traversal() {
        assert_eq!(valid_relative_src(".").unwrap(), PathBuf::new());
        assert_eq!(
            valid_relative_src("./src/lib").unwrap(),
            PathBuf::from("src/lib")
        );
        for bad in ["", "/etc", "../outside", "src/../../outside", ".."] {
            assert!(valid_relative_src(bad).is_err(), "{bad}");
        }
        let dir = Path::new("/tmp/gen/dsp");
        assert!(is_contained_normal_path(
            dir,
            Path::new("/tmp/gen/dsp/user/lib.blood")
        ));
        assert!(!is_contained_normal_path(dir, Path::new("/tmp/gen/dsp")));
        assert!(!is_contained_normal_path(
            dir,
            Path::new("/tmp/gen/dsp/user/../../outside")
        ));
        assert!(!is_contained_normal_path(dir, Path::new("/tmp/other/file")));
    }
}
