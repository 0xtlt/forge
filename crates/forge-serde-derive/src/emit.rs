use crate::model::{Field, Fields, Params, Shape};
use crate::{Attr, Fallible};
use std::collections::BTreeSet;

#[derive(Default)]
pub struct Code {
    pub serialize: String,
    pub serialize_fields: String,
    pub deserialize: String,
    pub special: String,
}

pub fn record(fields: &Fields, a: &Attr, params: &Params, ser: bool, de: bool) -> Fallible<Code> {
    let mut code = Code::default();
    let pattern = fields.pattern();
    let lt = params.fresh("__forge_de");
    let serializer = params.fresh("__S");
    if a.transparent {
        if fields.items.len() != 1 || fields.items[0].attr.flatten {
            return Err("transparent requires exactly one non-flattened field".into());
        }
        let field = &fields.items[0];
        if field.attr.skip_de || field.attr.skip_ser || field.attr.skip_if.is_some() {
            return Err("a transparent field cannot be skipped".into());
        }
        code.serialize = format!("let Self{pattern}=self;{}", field.write());
        code.deserialize = format!(
            "::core::result::Result::Ok(Self{{{}: {} }})",
            field.rust,
            field.read(&lt)
        );
        return Ok(code);
    }
    if fields.shape == Shape::Named {
        if ser {
            let entries = write_entries(fields, None, &serializer)?;
            code.serialize_fields=format!("#[inline(always)]
                fn serialize_fields<{serializer}:__fj::Serializer>(&self,__o:&mut {serializer},__first:&mut impl __fj::FieldKeys)->__fj::Result<()> {{
                    let Self{pattern}=self; {entries} ::core::result::Result::Ok(())
                }}");
            let keys = if fields.has_flatten() {
                "__fj::CheckedKeys::default()"
            } else {
                "true"
            };
            code.serialize=format!("__o.begin_map()?; __fj::Serialize::serialize_fields(self,__o,&mut {keys})?; __o.end_map()?;");
        }
        if de {
            code.deserialize =
                read_entries(fields, "Self", a.deny, a.default.as_deref(), None, &lt)?;
            code.special = accepted(fields, &lt);
            if !a.deny {
                code.special += &ordered(fields, params, &lt);
            }
        }
    } else {
        code.serialize = format!("let Self{pattern}=self;{}", write_tuple(fields));
        code.deserialize = read_tuple(fields, "Self", &lt);
    }
    Ok(code)
}

fn simple(name: &str) -> bool {
    name.bytes().all(|c| c >= 32 && c != b'"' && c != b'\\')
}

pub fn write_entries(fields: &Fields, tag: Option<&str>, serializer: &str) -> Fallible<String> {
    let mut keys = BTreeSet::new();
    if let Some(tag) = tag {
        keys.insert(tag);
    }
    let mut result = String::new();
    for field in &fields.items {
        let a = &field.attr;
        if a.skip_ser {
            continue;
        }
        let name = field.ser.as_str();
        let v = &field.binding;
        let mut guards = Vec::new();
        if let Some(p) = &a.skip_if {
            guards.push(format!("!{p}({v})"));
        }
        let stmt = if a.flatten {
            format!("__fj::Serialize::serialize_fields({v},__o,__first)?;")
        } else {
            if !keys.insert(name) {
                return Err(format!("duplicate serialized field '{name}'"));
            }
            let key = if simple(name) {
                let literal = format!("\"{name}\":");
                format!("__o.field({name:?},{literal:?},__is_first)?;")
            } else {
                format!("__o.key({name:?},__is_first)?;")
            };
            if a.serialize_with.is_none() {
                guards.push(format!(
                    "(!{serializer}::OMIT_NONE || !__fj::Serialize::is_none({v}))"
                ));
            }
            format!(
                "let __is_first=__fj::FieldKeys::insert_key(__first,{name:?},__o)?; {key} {}",
                field.write()
            )
        };
        if guards.is_empty() {
            result += &stmt
        } else {
            result += &format!("if {} {{ {stmt} }}", guards.join(" && "))
        }
    }
    Ok(result)
}

fn missing(field: &Field, base: Option<&str>) -> String {
    let v = &field.binding;
    if let Some(path) = &field.attr.default {
        return format!("{v}.unwrap_or_else({path})");
    }
    if base.is_some() {
        return format!("{v}.unwrap_or(__base.{})", field.rust);
    }
    let key = &field.de;
    let err = format!("ok_or_else(|| __d.error(concat!(\"missing field \",{key:?})))?");
    if field.attr.deserialize_with.is_some() {
        format!("{v}.{err}")
    } else {
        format!("{v}.or_else(__fj::Deserialize::missing).{err}")
    }
}

pub fn read_entries(
    fields: &Fields,
    ctor: &str,
    deny: bool,
    base: Option<&str>,
    tag: Option<&str>,
    lt: &str,
) -> Fallible<String> {
    let mut select = String::new();
    let (mut init, mut arms, mut construct, mut flatten) =
        (String::new(), String::new(), String::new(), String::new());
    let mut keys = BTreeSet::new();
    if let Some(tag) = tag {
        keys.insert(tag);
    }
    for (i, f) in fields.items.iter().enumerate() {
        let a = &f.attr;
        let rust = &f.rust;
        let v = &f.binding;
        if a.skip_de {
            let value = if base.is_some() && a.default.is_none() {
                format!("__base.{rust}")
            } else {
                f.default()
            };
            construct += &format!("{rust}: {value},");
            continue;
        }
        if a.flatten {
            // Reserve explicit record keys before handing leftovers to maps.
            // This also works for map aliases and wrappers such as Option.
            let ty = &f.ty;
            let take = format!("__fj::Tree::take_fields::<{ty}>(&mut __rest)");
            select += &format!(
                "let __keys{i}=if <{ty} as __fj::Deserialize<'{lt}>>::CATCH_ALL {{
                    ::core::option::Option::None
                }} else {{::core::option::Option::Some({take})}};"
            );
            let parse = format!("__fj::Tree::flatten(__d.source(),__offset,__keys{i})?");
            let value = if a.default.is_some() {
                format!(
                    "if __keys{i}.is_empty(){{ {} }}else{{ {parse} }}",
                    f.default()
                )
            } else if base.is_some() {
                format!("if __keys{i}.is_empty(){{ __base.{rust} }}else{{ {parse} }}")
            } else {
                parse
            };
            flatten += &format!(
                "let __keys{i}=__keys{i}.unwrap_or_else(||{take});
                 let {v}: {ty}={value};"
            );
            construct += &format!("{rust}:{v},");
            continue;
        }
        init += &format!(
            "let mut {v}: ::core::option::Option<{}>=::core::option::Option::None;",
            f.ty
        );
        for (j, key) in f.keys().enumerate() {
            if !keys.insert(key) {
                return Err(format!("duplicate deserialized field or alias '{key}'"));
            }
            init += &format!("const __K{i}_{j}:u64=__fj::key_id({key:?});");
            arms += &format!(
                "__K{i}_{j} if __key=={key:?}=>{{
                if {v}.is_some() {{return ::core::result::Result::Err(__d.error(concat!(\"duplicate field \",{key:?})));}}
                {v}=::core::option::Option::Some({});
            }},",
                f.read(lt)
            );
        }
        construct += &format!("{rust}: {},", missing(f, base));
    }
    let unknown = if !flatten.is_empty() {
        init += "let __offset=__d.offset(); let mut __rest=__fj::Fields::new();";
        if deny {
            flatten += "if !__rest.is_empty(){return ::core::result::Result::Err(__d.error(\"unknown field\"));}"
        }
        "__rest.push((__key,__d.capture()?))"
    } else if deny {
        "return ::core::result::Result::Err(__d.error(\"unknown field\"))"
    } else {
        "__d.skip()?"
    };
    let defaults = base
        .map(|p| format!("let __base:Self={p}();"))
        .unwrap_or_default();
    Ok(format!(
        "__d.begin_map()?; {init} let mut __first=true;
        while let ::core::option::Option::Some(__key)=__d.next_key(&mut __first)? {{
            match __fj::key_id(&__key) {{ {arms} _=>{unknown}, }}
        }}
        {select} {defaults} {flatten} ::core::result::Result::Ok({ctor}{{{construct}}})"
    ))
}

fn accepted(fields: &Fields, lt: &str) -> String {
    let mut clauses = Vec::new();
    for f in &fields.items {
        if f.attr.skip_de {
            continue;
        }
        if f.attr.flatten {
            clauses.push(format!(
                "<{} as __fj::Deserialize<'{lt}>>::accepts_field(__key)",
                f.ty
            ));
        } else {
            clauses.extend(f.keys().map(|k| format!("__key=={k:?}")));
        }
    }
    if clauses.is_empty() {
        clauses.push("false".into());
    }
    let mut test = clauses.join(" || ");
    if fields
        .items
        .iter()
        .any(|f| f.attr.flatten && !f.attr.skip_de)
    {
        test = format!("__fj::probe_field(|| {test})");
    }
    format!("fn accepts_field(__key:&str)->bool{{ {test} }}")
}

// Generate literal comparisons at each call site. Other formats implement
// the optional probe as a constant None, which eliminates this entire block.
fn ordered(fields: &Fields, params: &Params, lt: &str) -> String {
    let deserializer = params.fresh("__D");
    if !(1..=12).contains(&fields.items.len()) {
        return String::new();
    }
    let (mut enabled, mut prefixes, mut reads, mut values) =
        (String::new(), String::new(), String::new(), String::new());
    for (i, f) in fields.items.iter().enumerate() {
        let a = &f.attr;
        if a.skip_de
            || a.flatten
            || !a.aliases.is_empty()
            || a.deserialize_with.is_some()
            || !simple(&f.de)
        {
            return String::new();
        }
        let sep = if i == 0 { "{" } else { "," };
        let prefix = format!("{sep}\"{}\":\"", f.de);
        prefixes += &format!("{prefix:?},");
        enabled += &format!("<{} as __fj::Deserialize<'{lt}>>::PLAIN_STRING && ", f.ty);
        reads += &format!("__d.ordered_field({prefix:?},__keys,{})?,", i == 0);
        values += &format!("{}: __fj::Deserialize::plain(__d,__s[{i}])?,", f.rust);
    }
    format!(
        "#[inline(always)]
        fn read<{deserializer}:__fj::Deserializer<'{lt}>>(__d:&mut {deserializer})->__fj::Result<Self>{{
            if {enabled}true {{
                if let ::core::option::Option::Some(__s)=__d.ordered(&[{prefixes}],|__d,__keys|::core::option::Option::Some([{reads}])) {{
                    return ::core::result::Result::Ok(Self{{{values}}});
                }}
            }}
            <Self as __fj::Deserialize<'{lt}>>::deserialize(__d)
        }}"
    )
}

pub fn write_tuple(fields: &Fields) -> String {
    if fields.shape == Shape::Unit {
        return "__o.null()?;".into();
    }
    let many = fields.items.len() != 1;
    let mut write = String::new();
    if many {
        write += "__o.begin_seq()?; let mut __first=true;";
    }
    for f in &fields.items {
        if f.attr.skip_ser {
            if !many {
                write += "__o.null()?;";
            }
            continue;
        }
        let mut item = f.write();
        if many {
            item = format!("__o.element(__first)?; __first=false; {item}");
        }
        if let Some(p) = &f.attr.skip_if {
            let otherwise = if many { "" } else { "else {__o.null()?;}" };
            item = format!("if !{p}({}){{{item}}} {otherwise}", f.binding);
        }
        write += &item;
    }
    if many {
        write += "__o.end_seq()?;";
    }
    write
}

pub fn read_tuple(fields: &Fields, ctor: &str, lt: &str) -> String {
    if fields.shape == Shape::Unit {
        return format!("__d.null()?; ::core::result::Result::Ok({ctor})");
    }
    let many = fields.items.len() != 1;
    let mut read = String::new();
    let mut args = String::new();
    if many {
        read += "__d.begin_seq()?; let mut __first=true; let mut __ended=false;";
    }
    for f in &fields.items {
        let v = &f.binding;
        let value = if f.attr.skip_de {
            if !many {
                read += "__d.skip()?;";
            }
            f.default()
        } else if many {
            let fallback = if f.attr.default.is_some() {
                f.default()
            } else {
                "return ::core::result::Result::Err(__d.error(\"missing tuple element\"))".into()
            };
            format!("if !__ended && __d.element(&mut __first)? {{ {} }} else {{ __ended=true; {fallback} }}",f.read(lt))
        } else {
            f.read(lt)
        };
        read += &format!("let {v}: {}={value};", f.ty);
        args += &format!("{v},");
    }
    if many {
        read+="if !__ended && __d.element(&mut __first)?{return ::core::result::Result::Err(__d.error(\"too many tuple elements\"));}";
    }
    format!("{read} ::core::result::Result::Ok({ctor}({args}))")
}
