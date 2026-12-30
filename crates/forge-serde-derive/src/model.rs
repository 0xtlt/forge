use crate::{is, split, text, Attr, Delim, Fallible, Group, Site, Tok};
use std::collections::BTreeSet;

#[derive(Default)]
pub struct Params {
    pub declarations: String,
    pub args: String,
    pub lifetimes: String,
    pub where_clause: String,
    types: Vec<String>,
    ser: BTreeSet<String>,
    de: BTreeSet<String>,
    pub defaults: BTreeSet<String>,
}

impl Params {
    pub fn read(ts: &mut &[Tok]) -> Fallible<Self> {
        let mut p = Self::default();
        if !is(ts.first(), '<') {
            return Ok(p);
        }
        let mut depth = 0;
        let end = ts
            .iter()
            .enumerate()
            .find_map(|(i, t)| {
                if is(Some(t), '<') {
                    depth += 1
                }
                if is(Some(t), '>') && i > 0 && !is(ts.get(i - 1), '-') {
                    depth -= 1
                }
                (depth == 0).then_some(i)
            })
            .ok_or("unterminated generics")?;
        for param in split(ts[1..end].iter().cloned()) {
            let mut depth = 0;
            let end = param
                .iter()
                .position(|t| {
                    if is(Some(t), '<') {
                        depth += 1
                    }
                    if is(Some(t), '>') {
                        depth -= 1
                    }
                    depth == 0 && is(Some(t), '=')
                })
                .unwrap_or(param.len());
            p.declarations += &format!("{},", text(&param[..end]));
            let arg = match param.as_slice() {
                [tick, Tok::Ident(name), ..] if is(Some(tick), '\'') => {
                    p.lifetimes += &format!("+'{name}");
                    format!("'{name}")
                }
                [word, Tok::Ident(name), ..] if word.to_string() == "const" => name.to_string(),
                [Tok::Ident(name), ..] => {
                    p.types.push(name.to_string());
                    name.to_string()
                }
                _ => return Err("invalid generic parameter".into()),
            };
            p.args += &format!("{arg},");
        }
        *ts = &ts[end + 1..];
        Ok(p)
    }

    pub fn fresh(&self, base: &str) -> String {
        let mut name = base.to_owned();
        while self
            .args
            .split(',')
            .any(|arg| arg.trim_start_matches('\'').trim_start_matches("r#") == name)
        {
            name.push('_');
        }
        name
    }

    pub fn register(&mut self, fields: &Fields) {
        for field in &fields.items {
            let a = &field.attr;
            for ty in &self.types {
                if !field
                    .ty
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|id| id == ty)
                {
                    continue;
                }
                if !a.skip_ser && a.serialize_with.is_none() {
                    self.ser.insert(ty.clone());
                }
                if !a.skip_de && a.deserialize_with.is_none() {
                    self.de.insert(ty.clone());
                }
                if (a.skip_de && a.default.is_none())
                    || a.default.as_deref() == Some("::core::default::Default::default")
                {
                    self.defaults.insert(field.ty.clone());
                }
            }
        }
    }

    pub fn bounds(&self, ser: bool) -> String {
        let mut predicates = Vec::new();
        let lt = self.fresh("__forge_de");
        if !self.where_clause.is_empty() {
            predicates.push(self.where_clause.trim_start_matches("where").to_string());
        }
        if ser {
            predicates.extend(
                self.ser
                    .iter()
                    .map(|name| format!("{name}:__fj::Serialize")),
            );
        } else {
            predicates.extend(
                self.de
                    .iter()
                    .map(|name| format!("{name}:__fj::Deserialize<'{lt}>")),
            );
            predicates.extend(
                self.defaults
                    .iter()
                    .map(|ty| format!("{ty}: ::core::default::Default")),
            );
        }
        if predicates.is_empty() {
            String::new()
        } else {
            format!("where {}", predicates.join(","))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Unit,
    Tuple,
    Named,
}

pub struct Fields {
    pub shape: Shape,
    pub items: Vec<Field>,
}

pub struct Field {
    pub rust: String,
    pub binding: String,
    pub ty: String,
    pub ser: String,
    pub de: String,
    pub attr: Attr,
}

impl Field {
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.de.as_str()).chain(self.attr.aliases.iter().map(String::as_str))
    }
    pub fn read(&self, lt: &str) -> String {
        if let Some(path) = &self.attr.deserialize_with {
            format!("{path}(__d)?")
        } else {
            format!(
                "<{} as __fj::Deserialize<'{lt}>>::deserialize(__d)?",
                self.ty
            )
        }
    }
    pub fn write(&self) -> String {
        let v = &self.binding;
        if let Some(path) = &self.attr.serialize_with {
            format!("{path}({v},__o)?;")
        } else {
            format!("__fj::Serialize::serialize({v},__o)?;")
        }
    }
    pub fn default(&self) -> String {
        let path = self
            .attr
            .default
            .as_deref()
            .unwrap_or("::core::default::Default::default");
        format!("{path}()")
    }
}

fn visibility(group: &Group) -> bool {
    if group.delimiter() != Delim::Parenthesis {
        return false;
    }
    let mut tokens = group.stream().into_iter();
    let Some(Tok::Ident(word)) = tokens.next() else {
        return false;
    };
    match word.to_string().as_str() {
        "crate" | "super" | "self" => tokens.next().is_none(),
        "in" => tokens.next().is_some(),
        _ => false,
    }
}

impl Fields {
    pub fn has_flatten(&self) -> bool {
        self.items
            .iter()
            .any(|f| f.attr.flatten && !f.attr.skip_ser)
    }

    pub fn parse(group: Option<&Group>, rule: Option<&str>) -> Fallible<Self> {
        let mut result = Self {
            shape: Shape::Unit,
            items: vec![],
        };
        let Some(g) = group else { return Ok(result) };
        result.shape = match g.delimiter() {
            Delim::Brace => Shape::Named,
            Delim::Parenthesis => Shape::Tuple,
            _ => return Err("expected fields".into()),
        };
        for (i, row) in split(g.stream()).iter().enumerate() {
            let mut ts = row.as_slice();
            let attr = Attr::read(&mut ts, Site::Field)?;
            if ts.first().is_some_and(|t| t.to_string() == "pub") {
                ts = &ts[1..];
                if matches!(ts.first(), Some(Tok::Group(g)) if visibility(g)) {
                    ts = &ts[1..];
                }
            }
            let rust = if result.shape == Shape::Named {
                let [Tok::Ident(id), colon, rest @ ..] = ts else {
                    return Err("expected named field".into());
                };
                if !is(Some(colon), ':') {
                    return Err("expected ':' after field name".into());
                }
                ts = rest;
                id.to_string()
            } else {
                if attr.flatten {
                    return Err("flatten needs a named field".into());
                }
                i.to_string()
            };
            let (ser, de) = attr.names(&rust, rule, false);
            result.items.push(Field {
                rust,
                binding: format!("__v{i}"),
                ty: text(ts),
                ser,
                de,
                attr,
            });
        }
        Ok(result)
    }

    pub fn pattern(&self) -> String {
        let mut s = String::new();
        for f in &self.items {
            let v = if f.attr.skip_ser { "_" } else { &f.binding };
            s += &format!("{}:{v},", f.rust);
        }
        if self.shape == Shape::Unit {
            String::new()
        } else {
            format!("{{{s}}}")
        }
    }
}
