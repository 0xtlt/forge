use crate::emit::{self, Code};
use crate::model::{Fields, Params, Shape};
use crate::{split, Attr, Fallible, Group, Site, Tok};
use std::collections::BTreeSet;

pub fn generate(
    group: &Group,
    container: &Attr,
    params: &mut Params,
    ser: bool,
    de: bool,
) -> Fallible<Code> {
    let mut code = Code::default();
    let serializer = params.fresh("__S");
    let lt = params.fresh("__forge_de");
    let mut enc = String::new();
    let mut dec = String::new();
    let mut ser_names = BTreeSet::new();
    let mut de_names = BTreeSet::new();
    let internal = container.tag.is_some() && container.content.is_none();
    for row in split(group.stream()) {
        let mut ts = row.as_slice();
        let attr = Attr::read(&mut ts, Site::Variant)?;
        let name = ts.first().ok_or("expected enum variant")?.to_string();
        let (ser_name, de_name) = attr.names(&name, container.rename_all.as_deref(), true);
        let ctor = format!("Self::{name}");
        let group = match ts.get(1) {
            Some(Tok::Group(g)) => Some(g),
            _ => None,
        };
        let rule = attr
            .rename_all
            .as_deref()
            .or(container.rename_all_fields.as_deref());
        let mut fields = Fields::parse(group, rule)?;
        if internal && fields.shape == Shape::Tuple && fields.items.len() != 1 {
            return Err("tuple variants with a tag require #[forge(content = \"...\")]".into());
        }
        let custom = attr.serialize_with.is_some()
            || attr.deserialize_with.is_some()
            || attr.skip_if.is_some()
            || attr.default.is_some();
        if custom {
            if fields.shape != Shape::Tuple || fields.items.len() != 1 || internal {
                return Err("variant value hooks and defaults require a newtype payload with external, adjacent or untagged representation".into());
            }
            let target = &mut fields.items[0].attr;
            if attr.serialize_with.is_some() {
                target.serialize_with = attr.serialize_with.clone();
            }
            if attr.deserialize_with.is_some() {
                target.deserialize_with = attr.deserialize_with.clone();
            }
            if attr.skip_if.is_some() {
                target.skip_if = attr.skip_if.clone();
            }
            if attr.default.is_some() {
                target.default = attr.default.clone();
            }
        }
        for f in &mut fields.items {
            f.attr.skip_ser |= attr.skip_ser;
            f.attr.skip_de |= attr.skip_de;
        }
        params.register(&fields);
        if ser {
            let pattern = fields.pattern();
            if attr.skip_ser {
                enc += &format!(
                    "{ctor}{pattern}=>return ::core::result::Result::Err(__o.error(\"variant cannot be serialized\")),"
                );
            } else {
                if !container.untagged && !ser_names.insert(ser_name.clone()) {
                    return Err(format!("duplicate serialized variant '{ser_name}'"));
                }
                let body = write(&fields, &ser_name, container, &serializer)?;
                enc += &format!("{ctor}{pattern}=>{{{body}}},");
            }
        }
        if !de || attr.skip_de {
            continue;
        }
        let body = read(&fields, &ctor, container, &lt)?;
        if container.untagged {
            dec+=&format!("if let ::core::result::Result::Ok(__ok)=__fj::try_variant(__source,&__value,|__d| -> __fj::Result<Self> {{ {body} }}){{return ::core::result::Result::Ok(__ok)}}");
        } else {
            let mut patterns = Vec::new();
            for key in std::iter::once(&de_name).chain(&attr.aliases) {
                if !de_names.insert(key.clone()) {
                    return Err(format!("duplicate deserialized variant or alias '{key}'"));
                }
                patterns.push(format!("{key:?}"));
            }
            dec += &format!("{}=>{{{body}}},", patterns.join("|"));
        }
    }
    code.serialize = format!("match self {{{enc}}}");
    let start = "let __source=__d.source(); let __value=__d.capture()?;";
    code.deserialize = if container.untagged {
        format!("{start} {dec} ::core::result::Result::Err(__fj::Error::at(__source,__value.offset,\"no matching untagged variant\"))")
    } else {
        let opt = |s: &Option<String>| {
            s.as_deref().map_or_else(
                || "::core::option::Option::None".into(),
                |x| format!("::core::option::Option::Some({x:?})"),
            )
        };
        let (tag, content, deny) = (opt(&container.tag), opt(&container.content), container.deny);
        format!("{start} let __offset=__value.offset;
            let (__name,__payload)=__value.variant(__source,{tag},{content},{deny})?;
            match &*__name {{ {dec} _=>::core::result::Result::Err(__fj::Error::at(__source,__offset,\"unknown enum variant\")), }}")
    };
    Ok(code)
}

fn write(fields: &Fields, name: &str, a: &Attr, serializer: &str) -> Fallible<String> {
    let unit = fields.shape == Shape::Unit;
    let internal = a.tag.is_some() && a.content.is_none();
    let mut out = String::new();
    if let Some(tag) = &a.tag {
        out += &format!("__o.begin_map()?; __o.key({tag:?},true)?; __o.string({name:?})?;");
        if internal && (fields.shape == Shape::Tuple || fields.has_flatten()) {
            out += &format!(
                "let __first=&mut __fj::CheckedKeys::default();
                __fj::FieldKeys::insert_key(__first,{tag:?},__o)?;"
            );
        }
        if !unit {
            if let Some(key) = &a.content {
                out += &format!("__o.key({key:?},false)?;");
            }
        }
    } else if !a.untagged {
        if unit {
            return Ok(format!("__o.string({name:?})?;"));
        }
        out += &format!("__o.begin_map()?; __o.key({name:?},true)?;");
    }
    match fields.shape {
        Shape::Unit if a.untagged => out += "__o.null()?;",
        Shape::Unit => {}
        Shape::Named => {
            if !internal {
                out += "__o.begin_map()?;";
            }
            if !fields.has_flatten() {
                out += &format!("let __first=&mut {};", !internal);
            } else if !internal {
                out += "let __first=&mut __fj::CheckedKeys::default();";
            }
            out += &emit::write_entries(
                fields,
                if internal { a.tag.as_deref() } else { None },
                serializer,
            )?;
            if !internal {
                out += "__o.end_map()?;";
            }
        }
        Shape::Tuple if internal => {
            let field = &fields.items[0].attr;
            if field.serialize_with.is_some() {
                return Err(
                    "serialize_with on an internally tagged newtype field requires a content key"
                        .into(),
                );
            }
            if !field.skip_ser {
                let emit = "__fj::Serialize::serialize_fields(__v0,__o,__first)?;";
                if let Some(predicate) = &field.skip_if {
                    out += &format!("if !{predicate}(__v0) {{ {emit} }}");
                } else {
                    out += emit;
                }
            }
        }
        Shape::Tuple => out += &emit::write_tuple(fields),
    }
    if !a.untagged {
        out += "__o.end_map()?;";
    }
    Ok(out)
}

fn read(fields: &Fields, ctor: &str, a: &Attr, lt: &str) -> Fallible<String> {
    let internal = a.tag.is_some() && a.content.is_none();
    if fields.shape == Shape::Unit && !a.untagged {
        let check = if internal {
            if a.deny {
                "if matches!(__payload,::core::option::Option::Some(__fj::Value{data:__fj::Data::Map(ref f),..}) if !f.is_empty()){return ::core::result::Result::Err(__d.error(\"unknown field\"));}"
            } else {
                ""
            }
        } else {
            "if __payload.is_some(){return ::core::result::Result::Err(__d.error(\"unexpected enum payload\"));}"
        };
        return Ok(format!("{check} ::core::result::Result::Ok({ctor})"));
    }
    let body = if fields.shape == Shape::Named {
        emit::read_entries(
            fields,
            ctor,
            a.deny,
            None,
            if internal { a.tag.as_deref() } else { None },
            lt,
        )?
    } else {
        emit::read_tuple(fields, ctor, lt)
    };
    if a.untagged {
        return Ok(body);
    }
    let absent = if fields.shape == Shape::Tuple
        && fields.items.len() == 1
        && fields.items[0].attr.default.is_some()
    {
        format!(
            "return ::core::result::Result::Ok({ctor}({}))",
            fields.items[0].default()
        )
    } else {
        "return ::core::result::Result::Err(__d.error(\"missing enum payload\"))".into()
    };
    Ok(format!(
        "let ::core::option::Option::Some(__payload)=__payload else {{ {absent} }};
        let __d=&mut __fj::Tree::new(__source,__payload); {body}"
    ))
}
