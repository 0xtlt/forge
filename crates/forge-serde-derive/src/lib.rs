//! Token-tree only. Keep type syntax and generic bounds as Rust tokens.
//! Helpers inspect only the record structure and registered attributes.
mod attr;
mod emit;
mod enums;
mod model;

use attr::{Attr, Site};
use proc_macro::{Delimiter as Delim, Group, TokenStream, TokenTree as Tok};

type Fallible<T> = Result<T, String>;
type Tokens = Vec<Tok>;

#[proc_macro_derive(Serialize, attributes(forge, serde))]
pub fn serialize(input: TokenStream) -> TokenStream {
    expand(input, "::forge_std", true, false)
}

#[proc_macro_derive(Deserialize, attributes(forge, serde))]
pub fn deserialize(input: TokenStream) -> TokenStream {
    expand(input, "::forge_std", false, true)
}

#[proc_macro_derive(ForgeJson, attributes(forge, serde))]
pub fn derive(input: TokenStream) -> TokenStream {
    expand(input, "::forge_json", true, true)
}

#[proc_macro_derive(StdJson, attributes(forge, serde))]
pub fn std_derive(input: TokenStream) -> TokenStream {
    expand(input, "::forge_std", true, true)
}

fn expand(input: TokenStream, path: &str, ser: bool, de: bool) -> TokenStream {
    generate(input, path, ser, de)
        .and_then(|code| {
            code.parse()
                .map_err(|_| "invalid generated Forge implementation".into())
        })
        .unwrap_or_else(|e| format!("compile_error!({e:?});").parse().unwrap())
}

fn is(t: Option<&Tok>, c: char) -> bool {
    matches!(t, Some(Tok::Punct(p)) if p.as_char() == c)
}

fn text(ts: &[Tok]) -> String {
    ts.iter().cloned().collect::<TokenStream>().to_string()
}

fn split(tokens: impl IntoIterator<Item = Tok>) -> Vec<Tokens> {
    let (mut out, mut row, mut depth) = (Vec::new(), Tokens::new(), 0usize);
    for t in tokens {
        if is(Some(&t), ',') && depth == 0 {
            out.push(std::mem::take(&mut row));
            continue;
        }
        if is(Some(&t), '<') {
            depth += 1;
        }
        if is(Some(&t), '>') && !is(row.last(), '-') {
            depth = depth.saturating_sub(1);
        }
        row.push(t);
    }
    if !row.is_empty() {
        out.push(row);
    }
    out
}

fn generate(input: TokenStream, path: &str, ser: bool, de: bool) -> Fallible<String> {
    let tokens = input.into_iter().collect::<Tokens>();
    let mut ts = tokens.as_slice();
    let a = Attr::read(&mut ts, Site::Container)?;
    let index = ts
        .iter()
        .position(|t| matches!(t.to_string().as_str(), "struct" | "enum"))
        .ok_or("expected a struct or enum")?;
    let is_enum = ts[index].to_string() == "enum";
    let name = ts[index + 1].to_string();
    ts = &ts[index + 2..];
    let mut params = model::Params::read(&mut ts)?;
    let body = if let Some(Tok::Group(g)) = ts
        .first()
        .filter(|t| matches!(t,Tok::Group(g) if g.delimiter()==Delim::Parenthesis))
    {
        ts = &ts[1..];
        Some(g)
    } else if let Some(Tok::Group(g)) = ts.last() {
        ts = &ts[..ts.len() - 1];
        Some(g)
    } else {
        None
    };
    params.where_clause = text(ts)
        .trim_end_matches(';')
        .trim_end()
        .trim_end_matches(',')
        .to_owned();
    let generated = if is_enum {
        if a.transparent || a.default.is_some() {
            return Err("transparent and default apply to structs".into());
        }
        enums::generate(body.ok_or("expected enum body")?, &a, &mut params, ser, de)?
    } else {
        if a.tag.is_some() || a.untagged || a.rename_all_fields.is_some() {
            return Err("tag, untagged and rename_all_fields apply to enums".into());
        }
        let fields = model::Fields::parse(body, a.rename_all.as_deref())?;
        if a.default.as_deref() == Some("::core::default::Default::default") {
            params.defaults.insert("Self".into());
        }
        params.register(&fields);
        emit::record(&fields, &a, &params, ser, de)?
    };
    let mut result = String::new();
    let path = a.path.as_deref().unwrap_or(path);
    let target = format!("{name}<{}>", params.args);
    if ser {
        let bounds = params.bounds(true);
        let serializer = params.fresh("__S");
        let imp = &params.declarations;
        let code = generated.serialize;
        let fields = generated.serialize_fields;
        result+=&format!("impl<{imp}> __fj::Serialize for {target} {bounds} {{
            #[inline]
            fn serialize<{serializer}:__fj::Serializer>(&self,__o:&mut {serializer})->__fj::Result<()>{{ {code} ::core::result::Result::Ok(()) }}
            {fields}
        }}");
    }
    if de {
        let bounds = params.bounds(false);
        let deserializer = params.fresh("__D");
        let lt = params.fresh("__forge_de");
        let imp = &params.declarations;
        let lifetimes = &params.lifetimes;
        let code = generated.deserialize;
        let special = generated.special;
        result+=&format!("impl<'{lt}:'{lt}{lifetimes},{imp}> __fj::Deserialize<'{lt}> for {target} {bounds} {{
            fn deserialize<{deserializer}:__fj::Deserializer<'{lt}>>(__d:&mut {deserializer})->__fj::Result<Self>{{
                {code}
            }}
            {special}
        }}");
    }
    Ok(format!(
        "const _: () = {{
        use {path}::__private as __fj;
        use __fj::{{Deserializer as _, Serializer as _}};
        {result}
    }};"
    ))
}
