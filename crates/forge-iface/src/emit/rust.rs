use super::*;

fn ty(t: &str) -> String {
    if t == "unit" { "()".into() } else { local(t) }
}
fn decode(i: &Interface, t: &str, v: &str) -> String {
    if t == "bool" {
        format!("match {v} {{0=>false,1=>true,_=>std::process::abort()}}")
    } else if let Some(cases) = i.cases(t) {
        let arms = join(cases.iter().map(|(n, k)| format!("{n}=>{}::{k}", ty(t))));
        format!("match {v} {{{arms},_=>std::process::abort()}}")
    } else if matches!(t, "u8" | "i8" | "u16" | "i16") {
        format!("{t}::try_from({v}).unwrap_or_else(|_|std::process::abort())")
    } else {
        v.into()
    }
}
fn encode(i: &Interface, t: &str, v: &str) -> String {
    if i.cases(t).is_some() {
        format!("{v} as u32")
    } else if i.contract.widen(t) != t {
        format!("{}::from({v})", i.contract.widen(t))
    } else {
        v.into()
    }
}
fn owned(t: &Type) -> String {
    match t {
        Type::Own(n) => format!("Own<{}>", ty(n)),
        Type::OwnedString => "OwnedString".into(),
        Type::OwnedBytes => "OwnedBytes".into(),
        _ => format!("OwnedVec<{}>", ty(t.element().unwrap())),
    }
}
impl Generator<'_> {
    pub(super) fn rust(&self) -> String {
        let i = self.i;
        let mut s = String::from(
            "#![allow(dead_code, non_camel_case_types, non_snake_case, unused_unsafe, unused_variables)]\n",
        );
        if i.uses_ownership() {
            if self.bindings.is_some() {
                s.push_str("pub use super::{fa_buffer_v1, OwnedVec, OwnedBytes, OwnedString, Resource, Own, Borrow, fh1_live, fh1_domain};\n");
            } else {
                s.push_str(include_str!("ownership.rs.in"));
            }
        }
        for (n, d) in &i.contract.types {
            let name = ty(n);
            if let Some((module, original)) = self.alias(n) {
                writeln!(s, "pub use super::{module}::{original} as {name};").unwrap();
                continue;
            }
            if matches!(d, Definition::Resource) {
                let tag = i.tag(n);
                let (visibility, scope) = if self.bindings.is_some() {
                    ("pub(super) ", "super::")
                } else {
                    ("", "")
                };
                writeln!(s,"pub struct {name}({visibility}u64);\nimpl Resource for {name} {{const TAG:u64={tag};}}\nimpl {name} {{pub fn context(&self)->*mut std::ffi::c_void {{unsafe {{{scope}fh1_context(self.0, Self::TAG)}}}}}}").unwrap();
                writeln!(s, "impl<'a> std::convert::From<&'a {name}> for Borrow<'a, {name}> {{ fn from(m: &'a {name}) -> Self {{ Self(&m.0, std::marker::PhantomData) }} }}").unwrap();
                continue;
            }
            s.push_str("#[derive(Clone,Copy,Debug,PartialEq)]\n");
            match d {
                Definition::Resource => continue,
                Definition::Record(fields) => {
                    writeln!(s, "#[repr(C)] pub struct {name} {{").unwrap();
                    for f in fields {
                        writeln!(s, "pub {}: {},", f.name, ty(f.ty.pod().unwrap())).unwrap()
                    }
                    s.push_str("}\n");
                    for (f, o) in fields.iter().zip(&i.layouts[n].offsets) {
                        writeln!(
                            s,
                            "const _: () = assert!(std::mem::offset_of!({name}, {}) == {o});",
                            f.name
                        )
                        .unwrap()
                    }
                }
                Definition::Variant(cases) => {
                    // repr(C, u32) is a tag followed by a separate payload union.
                    let repr = if i.layouts[n].offsets.len() == 1 {
                        "u32"
                    } else {
                        "C, u32"
                    };
                    writeln!(s, "#[repr({repr})] pub enum {name} {{").unwrap();
                    for (tag, case) in cases {
                        let arg = case
                            .payload
                            .as_ref()
                            .map(|t| format!("({})", ty(t.pod().unwrap())))
                            .unwrap_or_default();
                        writeln!(s, "{}{arg} = {tag},", case.name).unwrap();
                    }
                    s.push_str("}\n")
                }
                Definition::Enum(cases) => {
                    writeln!(s, "#[repr(u32)] pub enum {name} {{").unwrap();
                    for (v, k) in cases {
                        writeln!(s, "{k} = {v},").unwrap()
                    }
                    s.push_str("}\n")
                }
            }
            let l = &i.layouts[n];
            writeln!(
                s,
                "const _: () = assert!(size_of::<{name}>() == {} && align_of::<{name}>() == {});",
                l.size, l.align
            )
            .unwrap();
        }
        for t in i.validators() {
            writeln!(s, "unsafe extern \"C\" {{ fn {}(p:*const u8,n:usize); }}", t).unwrap()
        }
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let raw = join(l.params.iter().map(|p| {
                format!(
                    "{}: {}{}",
                    p.name,
                    match p.mode {
                        Mode::Read => "*const ",
                        Mode::Take | Mode::Write => "*mut ",
                        Mode::Value => "",
                    },
                    ty(&p.ty)
                )
            }));
            let sig = format!("fn {}({raw}) -> {}", l.symbol, ty(&l.returns));
            let mut lifetime = "";
            let mut params = vec![];
            let mut call = vec![];
            let mut before = String::new();
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("a{j}");
                if p.ty.transfer() {
                    let v = owned(&p.ty);
                    params.push(format!("{a}: {v}"));
                    if self.export {
                        let raw = if p.ty.element().is_some() {
                            format!("fa_buffer_v1::take({a})")
                        } else {
                            format!("{a}.replace(0)")
                        };
                        call.push(format!("<{v}>::adopt({raw})"));
                    } else {
                        writeln!(before, "let mut {a}={a};").unwrap();
                        let field = if p.ty == Type::OwnedString { "0.raw" } else { "raw" };
                        call.push(format!("&mut {a}.{field}"));
                    }
                } else if let Type::Borrow(r) = &p.ty {
                    let r = ty(r);
                    if self.export {
                        params.push(format!("{a}: &{r}"));
                        call.push(format!("&{r}({a})"));
                    } else {
                        lifetime = "<'a>";
                        params.push(format!("{a}: impl std::convert::Into<Borrow<'a, {r}>>"));
                        call.push(format!("*{a}.into().0"));
                    }
                } else if let Some(t) = p.ty.view() {
                    let view = if p.ty == Type::StrView {
                        "&str".into()
                    } else {
                        format!("&[{}]", ty(t))
                    };
                    params.push(format!("{a}: {view}"));
                    if self.export {
                        writeln!(before,"{}({a}.cast(), n{j});\nlet x{j} = if n{j}==0 {{ &[] }} else {{ std::slice::from_raw_parts({a},n{j}) }};",i.check(view_key(&p.ty))).unwrap();
                        call.push(if p.ty == Type::StrView {
                            format!("std::str::from_utf8_unchecked(x{j})")
                        } else {
                            format!("x{j}")
                        });
                    } else {
                        call.push(format!("if {a}.is_empty() {{std::ptr::null()}} else {{{a}.as_ptr()}}"));
                        call.push(format!("{a}.len()"))
                    }
                } else {
                    let t = p.ty.pod().unwrap();
                    params.push(format!("{a}: {}", ty(t)));
                    if i.contract.record(t) {
                        if self.export {
                            writeln!(before, "{}({a}.cast(),1);", i.check(t)).unwrap()
                        }
                        call.push(format!("{}{a}", if self.export { "*" } else { "&" }));
                    } else {
                        call.push(if self.export {
                            decode(i, t, &a)
                        } else {
                            encode(i, t, &a)
                        })
                    }
                }
            }
            let mut ret = if f.success().transfer() {
                owned(f.success())
            } else {
                ty(&l.value)
            };
            if l.optional {
                ret = format!("Option<{ret}>")
            }
            if let Some(e) = &l.error {
                ret = format!("Result<{ret},{}>", ty(e))
            }
            if self.export {
                let args = join(params.iter().map(|p| p.split_once(": ").unwrap().1.into()));
                writeln!(s,"#[unsafe(no_mangle)] pub unsafe extern \"C\" {sig} {{ unsafe {{\nlet checked: fn({args}) -> {ret} = crate::implementation::{n};\n{before}\nlet value = checked({});",call.join(", ")).unwrap();
                if l.error.is_some() {
                    s.push_str("let value = match value { Ok(v)=>v, Err(e)=>return e as u32 };\n")
                }
                if l.presence() {
                    s.push_str("present.write(value.is_some() as u8);\n")
                }
                if l.optional {
                    writeln!(s, "let Some(value) = value else {{return 0}};").unwrap()
                }
                if l.out {
                    s.push_str(if f.success().transfer() {
                        "out.write(value.take());\n"
                    } else {
                        "out.write(value);\n"
                    })
                }
                if l.status() {
                    s.push_str(if l.optional && !l.presence() { "1\n" } else { "0\n" })
                } else if !l.out {
                    writeln!(s, "{}", encode(i, &l.value, "value")).unwrap()
                }
            } else {
                writeln!(
                    s,
                    "unsafe extern \"C\" {{ {sig}; }}\npub fn {n}{lifetime}({}) -> {ret} {{ unsafe {{",
                    params.join(", ")
                )
                .unwrap();
                s.push_str(&before);
                if l.presence() {
                    s.push_str("let mut has = 0u8;\n");
                    call.push("&mut has".into())
                }
                if l.out {
                    writeln!(s, "let mut out=std::mem::MaybeUninit::<{}>::uninit();", ty(&l.value)).unwrap();
                    call.push("out.as_mut_ptr()".into());
                }
                writeln!(s, "let raw = {}({});", l.symbol, call.join(", ")).unwrap();
                if let Some(e) = &l.error {
                    writeln!(s, "if raw != 0 {{ return Err({}); }}", decode(i, e, "raw")).unwrap()
                }
                if l.optional {
                    let (flag, none) = if l.presence() {
                        ("has", "Ok(None)")
                    } else {
                        ("raw", "None")
                    };
                    writeln!(
                        s,
                        "if {flag} == 0 {{return {none}}} if {flag} != 1 {{std::process::abort()}}"
                    )
                    .unwrap();
                }
                let mut value = if l.out {
                    writeln!(s, "{}(out.as_ptr().cast(),1);", i.output_check(n)).unwrap();
                    if f.success().transfer() {
                        format!("<{}>::adopt(out.assume_init())", owned(f.success()))
                    } else {
                        "out.assume_init()".into()
                    }
                } else if l.value == "unit" {
                    "()".into()
                } else {
                    decode(i, &l.value, "raw")
                };
                if l.optional {
                    value = format!("Some({value})")
                }
                if l.error.is_some() {
                    value = format!("Ok({value})")
                }
                writeln!(s, "{value}").unwrap();
            }
            s.push_str("} }\n")
        }
        s
    }
}
