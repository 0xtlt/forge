use crate::{is, split, Fallible, Tok, Tokens};
use proc_macro::TokenStream;
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Site {
    Container,
    Variant,
    Field,
}

#[derive(Default)]
pub struct Attr {
    pub ser: Option<String>,
    pub de: Option<String>,
    pub aliases: Vec<String>,
    pub rename_all: Option<String>,
    pub rename_all_fields: Option<String>,
    pub default: Option<String>,
    pub skip_ser: bool,
    pub skip_de: bool,
    pub skip_if: Option<String>,
    pub flatten: bool,
    pub transparent: bool,
    pub deny: bool,
    pub tag: Option<String>,
    pub content: Option<String>,
    pub untagged: bool,
    pub serialize_with: Option<String>,
    pub deserialize_with: Option<String>,
    pub path: Option<String>,
}

impl Attr {
    pub fn read(ts: &mut &[Tok], site: Site) -> Fallible<Self> {
        let mut a = Self::default();
        let mut seen = BTreeSet::new();
        while is(ts.first(), '#') {
            let [_, Tok::Group(g), rest @ ..] = *ts else {
                return Err("invalid attribute".into());
            };
            *ts = rest;
            let opts = g.stream().into_iter().collect::<Tokens>();
            let Some(name) = opts.first().map(ToString::to_string) else {
                continue;
            };
            if name != "forge" && name != "serde" {
                continue;
            }
            let [_, Tok::Group(group)] = opts.as_slice() else {
                return Err(format!("use #[{name}(...)]"));
            };
            for opt in split(group.stream()) {
                let key = opt.first().ok_or("empty forge option")?.to_string();
                let key = key.as_str();
                let allowed = match key {
                    "deny_unknown_fields"
                    | "tag"
                    | "content"
                    | "untagged"
                    | "transparent"
                    | "rename_all_fields" => site == Site::Container,
                    "crate" => site == Site::Container && name == "forge",
                    "rename_all" => site != Site::Field,
                    "default" | "rename" => true,
                    "alias"
                    | "skip"
                    | "skip_serializing"
                    | "skip_deserializing"
                    | "skip_serializing_if"
                    | "with"
                    | "serialize_with"
                    | "deserialize_with" => site != Site::Container,
                    "flatten" => site == Site::Field,
                    _ => false,
                };
                if !allowed {
                    if name == "serde" {
                        continue;
                    }
                    return Err(format!(
                        "unsupported #[forge] option '{key}' at this location"
                    ));
                }
                if key != "alias" && !seen.insert(key.to_owned()) {
                    return Err(format!("duplicate forge option '{key}'"));
                }
                let arg = || literal_arg(&opt, key);
                let path = || check_path(arg()?);
                match key {
                    "rename" => {
                        if let [_, Tok::Group(directions)] = opt.as_slice() {
                            for sub in split(directions.stream()) {
                                let side = sub.first().ok_or("empty rename direction")?.to_string();
                                let dest = match side.as_str() {
                                    "serialize" => &mut a.ser,
                                    "deserialize" => &mut a.de,
                                    _ => return Err(format!("unknown rename direction '{side}'")),
                                };
                                if dest.replace(literal_arg(&sub, &side)?).is_some() {
                                    return Err(format!("duplicate rename direction '{side}'"));
                                }
                            }
                            if a.ser.is_none() && a.de.is_none() {
                                return Err("rename requires a name".into());
                            }
                        } else {
                            let s = arg()?;
                            a.ser = Some(s.clone());
                            a.de = Some(s);
                        }
                    }
                    "alias" => a.aliases.push(arg()?),
                    "rename_all" | "rename_all_fields" => {
                        let s = arg()?;
                        if !RULES.contains(&s.as_str()) {
                            return Err(format!(
                                "invalid {key} rule '{s}', expected one of {}",
                                RULES.join(", ")
                            ));
                        }
                        if key == "rename_all" {
                            a.rename_all = Some(s)
                        } else {
                            a.rename_all_fields = Some(s)
                        }
                    }
                    "default" => {
                        a.default = Some(if opt.len() == 1 {
                            "::core::default::Default::default".into()
                        } else {
                            path()?
                        })
                    }
                    "skip_serializing_if" => a.skip_if = Some(path()?),
                    "serialize_with" => a.serialize_with = Some(path()?),
                    "deserialize_with" => a.deserialize_with = Some(path()?),
                    "with" => {
                        let p = path()?;
                        a.serialize_with = Some(format!("{p}::serialize"));
                        a.deserialize_with = Some(format!("{p}::deserialize"));
                    }
                    "tag" => a.tag = Some(arg()?),
                    "content" => a.content = Some(arg()?),
                    "crate" => a.path = Some(path()?),
                    _ if opt.len() != 1 => return Err(format!("'{key}' takes no argument")),
                    "skip" => {
                        a.skip_ser = true;
                        a.skip_de = true;
                    }
                    "skip_serializing" => a.skip_ser = true,
                    "skip_deserializing" => a.skip_de = true,
                    "flatten" => a.flatten = true,
                    "transparent" => a.transparent = true,
                    "deny_unknown_fields" => a.deny = true,
                    "untagged" => a.untagged = true,
                    _ => return Err(format!("unsupported forge option '{key}'")),
                }
            }
        }
        if seen.contains("with")
            && (seen.contains("serialize_with") || seen.contains("deserialize_with"))
        {
            return Err("with already defines serialize_with and deserialize_with".into());
        }
        if a.content.is_some() && (a.tag.is_none() || a.tag == a.content) {
            return Err("content needs a distinct tag".into());
        }
        if a.untagged && a.tag.is_some() {
            return Err("untagged cannot be combined with tag or content".into());
        }
        if a.flatten && (a.serialize_with.is_some() || a.deserialize_with.is_some()) {
            return Err("flatten cannot use a custom value codec".into());
        }
        Ok(a)
    }

    pub fn names(&self, name: &str, rule: Option<&str>, variant: bool) -> (String, String) {
        let fallback = rename(name.trim_start_matches("r#"), rule, variant);
        (
            self.ser.clone().unwrap_or_else(|| fallback.clone()),
            self.de.clone().unwrap_or(fallback),
        )
    }
}

fn check_path(path: String) -> Fallible<String> {
    // Parse as a Rust path before placing user-supplied text in an impl.
    let tokens = path
        .parse::<TokenStream>()
        .map_err(|_| format!("invalid path '{path}'"))?
        .into_iter()
        .collect::<Tokens>();
    let mut ts = tokens.as_slice();
    if is(ts.first(), ':') && is(ts.get(1), ':') {
        ts = &ts[2..];
    }
    loop {
        let [Tok::Ident(_), rest @ ..] = ts else {
            return Err(format!("expected a Rust path, got '{path}'"));
        };
        if rest.is_empty() {
            return Ok(path);
        }
        if !is(rest.first(), ':') || !is(rest.get(1), ':') {
            return Err(format!("expected a Rust path, got '{path}'"));
        }
        ts = &rest[2..];
    }
}

fn literal_arg(opt: &[Tok], name: &str) -> Fallible<String> {
    if let [_, eq, Tok::Literal(l)] = opt {
        if is(Some(eq), '=') {
            return unquote(&l.to_string());
        }
    }
    Err(format!("expected {name} = \"...\""))
}

// proc_macro exposes the Rust spelling. Decode it before applying case rules
// and detecting colliding wire names, then quote it again with Debug.
fn unquote(lit: &str) -> Fallible<String> {
    if let Some(raw) = lit.strip_prefix('r') {
        if let Some((hashes, tail)) = raw.split_once('"') {
            if let Some(s) = tail.strip_suffix(&format!("\"{hashes}")) {
                return Ok(s.into());
            }
        }
    }
    let raw = lit
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or("expected string literal")?;
    let mut it = raw.chars().peekable();
    let mut out = String::new();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        out.push(match it.next().ok_or("incomplete escape")? {
            x @ ('\\' | '\'' | '"') => x,
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '0' => '\0',
            'x' => {
                let digits = it.by_ref().take(2).collect::<String>();
                u8::from_str_radix(&digits, 16).map_err(|_| "invalid hex escape")? as char
            }
            'u' => {
                if it.next() != Some('{') {
                    return Err("invalid Unicode escape".into());
                }
                let digits = it
                    .by_ref()
                    .take_while(|c| *c != '}')
                    .filter(|c| *c != '_')
                    .collect::<String>();
                u32::from_str_radix(&digits, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or("invalid Unicode escape")?
            }
            '\n' => {
                while it.next_if(|c| c.is_whitespace()).is_some() {}
                continue;
            }
            _ => return Err("unsupported string escape".into()),
        });
    }
    Ok(out)
}

const RULES: &[&str] = &[
    "lowercase",
    "UPPERCASE",
    "PascalCase",
    "camelCase",
    "snake_case",
    "SCREAMING_SNAKE_CASE",
    "kebab-case",
    "SCREAMING-KEBAB-CASE",
];

fn rename(name: &str, rule: Option<&str>, variant: bool) -> String {
    let Some(rule) = rule else { return name.into() };
    let snake = || {
        if !variant {
            return name.to_owned();
        }
        let mut s = String::new();
        for (i, c) in name.chars().enumerate() {
            if i != 0 && c.is_uppercase() {
                s.push('_')
            }
            s.push(c.to_ascii_lowercase());
        }
        s
    };
    let pascal = || {
        if variant {
            return name.to_owned();
        }
        let mut s = String::new();
        for word in name.split('_') {
            let mut chars = word.chars();
            if let Some(c) = chars.next() {
                s.push(c.to_ascii_uppercase());
                s.push_str(chars.as_str())
            }
        }
        s
    };
    match rule {
        "lowercase" if variant => name.to_ascii_lowercase(),
        "UPPERCASE" => name.to_ascii_uppercase(),
        "PascalCase" => pascal(),
        "camelCase" => {
            let mut s = pascal();
            if let Some(first) = s.get_mut(0..1) {
                first.make_ascii_lowercase()
            }
            s
        }
        "snake_case" => snake(),
        "SCREAMING_SNAKE_CASE" => snake().to_ascii_uppercase(),
        "kebab-case" => snake().replace('_', "-"),
        "SCREAMING-KEBAB-CASE" => snake().to_ascii_uppercase().replace('_', "-"),
        _ => name.into(),
    }
}
