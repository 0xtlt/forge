use super::*;

pub(super) fn ty(i: &Interface, t: &str) -> String {
    match t {
        "fa_buffer_v1" => t.into(),
        "unit" => "void".into(),
        "bool" => "bool".into(),
        "usize" => "uintptr_t".into(),
        "isize" => "intptr_t".into(),
        "f32" => "float".into(),
        "f64" => "double".into(),
        _ if scalar(t) => format!("{}int{}_t", if t.starts_with('u') { "u" } else { "" }, &t[1..]),
        _ if t.contains('.') => local(t),
        _ => format!("{}_{t}", i.module()),
    }
}
pub(super) fn business_name(name: &str, l: &LoweredFunction) -> String {
    if l.optional && !l.presence() {
        format!("try_{name}")
    } else {
        name.into()
    }
}

/// A nominal type can appear in several generated headers. It must always
/// have the same owner, even when underscores make the spelling ambiguous.
pub fn validate_c_symbols<'a>(interfaces: impl IntoIterator<Item = &'a Interface>) -> Result<(), String> {
    let mut owners = BTreeMap::new();
    let mut claim = |symbol: String, owner: String| {
        if let Some(first) = owners.get(&symbol) {
            if first != &owner {
                return Err(format!("C identifier {symbol} collides between {first} and {owner}"));
            }
        } else {
            owners.insert(symbol, owner);
        }
        Ok(())
    };
    for i in interfaces {
        let module = i.module();
        for (n, def) in &i.contract.types {
            let owner = if n.contains('.') {
                n.clone()
            } else {
                format!("{module}.{n}")
            };
            let name = ty(i, n);
            claim(name.clone(), format!("type {owner}"))?;
            let mut constant = |case: &str| claim(format!("{name}_{case}"), format!("{owner}::{case}"));
            match def {
                Definition::Enum(cases) => {
                    for case in cases.values() {
                        constant(case)?;
                    }
                }
                Definition::Variant(cases) => {
                    for case in cases.values() {
                        constant(&case.name)?;
                    }
                }
                Definition::Resource => {
                    let helpers = ["TYPE", "create", "context", "borrow", "end", "close"];
                    for helper in helpers {
                        constant(helper)?;
                    }
                    if n.contains('.') {
                        for helper in helpers {
                            claim(
                                format!("{module}_{name}_{helper}"),
                                format!("{module} re-export of {owner}::{helper}"),
                            )?;
                        }
                    }
                }
                Definition::Record(_) => {}
            }
        }
        if i.uses_ownership() {
            claim(format!("{module}_fh1"), format!("runtime {module}"))?;
        }
        for (n, l) in &i.lowered {
            claim(
                format!("{module}_{}", business_name(n, l)),
                format!("wrapper {module}.{n}"),
            )?;
            claim(l.symbol.clone(), format!("export {module}.{n}"))?;
        }
        claim(i.sentinel.clone(), format!("contract {module}"))?;
        for t in i.validators() {
            claim(t.clone(), format!("validator {module}.{t}"))?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Header {
    Private,
    Published,
    Cdef,
}

fn declare(i: &Interface, header: Header, n: &str, seen: &mut BTreeSet<String>, s: &mut String) {
    if scalar(n) || !seen.insert(n.into()) {
        return;
    }
    let name = ty(i, n);
    let mut body = String::new();
    let mut checks = String::new();
    match &i.contract.types[n] {
        Definition::Resource => {
            let tag = i.tag(n);
            // Two libraries can each embed a private copy of the same
            // dependency. Share its wire typedef, never its runtime binding.
            let helper = if header == Header::Published && n.contains('.') {
                format!("{}_{name}", i.module())
            } else {
                name.clone()
            };
            let api = if header == Header::Published {
                format!("{}_fh1.", i.module())
            } else {
                "fh1_".into()
            };
            writeln!(
                s,
                "#ifndef FH1_DEFINED_{name}
#define FH1_DEFINED_{name}
typedef uint64_t {name};
#endif
#ifndef {helper}_TYPE
#define {helper}_TYPE UINT64_C({tag})
static inline {name} {helper}_create(void *p, fh1_drop_fn d) {{return {api}create({helper}_TYPE,p,d,0);}}
static inline void *{helper}_context({name} h) {{return {api}context(h,{helper}_TYPE);}}
static inline void *{helper}_borrow({name} h) {{return {api}begin(h,{helper}_TYPE);}}
static inline void {helper}_end({name} h) {{{api}end(h);}}
static inline void {helper}_close({name} *h) {{{api}close(h);}}
#endif"
            )
            .unwrap();
            return;
        }
        Definition::Enum(cases) => {
            writeln!(body, "typedef uint32_t {name};").unwrap();
            if header != Header::Cdef {
                for (v, k) in cases {
                    writeln!(body, "#define {name}_{k} UINT32_C({v})").unwrap()
                }
            }
        }
        Definition::Variant(cases) => {
            body.push_str("typedef struct {\n    uint32_t tag;\n");
            let mut payload = String::new();
            for (tag, case) in cases {
                let k = &case.name;
                if header != Header::Cdef {
                    writeln!(body, "#define {name}_{k} UINT32_C({tag})").unwrap();
                }
                if let Some(t) = &case.payload {
                    let t = t.pod().unwrap();
                    declare(i, header, t, seen, s);
                    writeln!(payload, "        {} {k};", ty(i, t)).unwrap();
                }
            }
            if !payload.is_empty() {
                writeln!(body, "    union {{\n{payload}    }} payload;").unwrap();
                writeln!(
                    checks,
                    "_Static_assert(offsetof({name}, payload) == {}, \"fh1 payload\");",
                    i.layouts[n].offsets[1]
                )
                .unwrap();
            }
            writeln!(body, "}} {name};").unwrap();
        }
        Definition::Record(fields) => {
            writeln!(body, "typedef struct {{").unwrap();
            for f in fields {
                let t = f.ty.pod().unwrap();
                declare(i, header, t, seen, s);
                writeln!(body, "    {} {};", ty(i, t), f.name).unwrap();
            }
            writeln!(body, "}} {name};").unwrap();
            for (f, off) in fields.iter().zip(&i.layouts[n].offsets) {
                writeln!(
                    checks,
                    "_Static_assert(offsetof({name}, {}) == {off}, \"fh1 offset\");",
                    f.name
                )
                .unwrap();
            }
        }
    }
    if header == Header::Cdef {
        s.push_str(&body);
        return;
    }
    let l = &i.layouts[n];
    writeln!(
        s,
        "#ifndef FH1_DEFINED_{name}\n#define FH1_DEFINED_{name}\n{body}#endif"
    )
    .unwrap();
    writeln!(
        s,
        "{checks}_Static_assert(sizeof({name}) == {} && _Alignof({name}) == {}, \"fh1 layout\");",
        l.size, l.align
    )
    .unwrap();
}
pub(super) fn types(i: &Interface) -> String {
    header_types(i, false)
}
fn header_types(i: &Interface, published: bool) -> String {
    let mut s = format!(
        "#include <stdbool.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n_Static_assert(sizeof(void*) * 8 == {}, \"fh1 pointer width\");\n",
        i.target.pointer_bits
    );
    if i.uses_ownership() {
        i.ownership_header(&mut s, published);
    }
    let mut seen = BTreeSet::new();
    let header = if published { Header::Published } else { Header::Private };
    for n in i.contract.types.keys() {
        declare(i, header, n, &mut seen, &mut s)
    }
    s.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n");
    for t in i.validators() {
        writeln!(s, "void {t}(const void *, size_t);").unwrap()
    }
    s.push_str("#ifdef __cplusplus\n}\n#endif\n");
    s
}
fn validate(i: &Interface, t: &str, off: u64, s: &mut String) {
    if t == "bool" {
        writeln!(s, "if (p[{off}] > 1) abort();").unwrap()
    } else if let Some(cases) = i.cases(t) {
        writeln!(s, "{{ uint32_t v; memcpy(&v, p+{off}, 4); switch(v) {{").unwrap();
        for v in cases.keys() {
            writeln!(s, "case {v}: break;").unwrap()
        }
        s.push_str("default: abort(); } }\n");
    } else if let Some(Definition::Variant(cases)) = i.contract.types.get(t) {
        writeln!(s, "{{ uint32_t tag; memcpy(&tag, p+{off}, 4); switch(tag) {{").unwrap();
        for (tag, c) in cases {
            writeln!(s, "case {tag}:").unwrap();
            if let Some(t2) = &c.payload {
                validate(i, t2.pod().unwrap(), off + i.layouts[t].offsets[1], s);
            }
            s.push_str("break;\n");
        }
        s.push_str("default: abort(); } }\n");
    } else if let Some(Definition::Record(fs)) = i.contract.types.get(t) {
        for (f, o) in fs.iter().zip(&i.layouts[t].offsets) {
            validate(i, f.ty.pod().unwrap(), off + o, s)
        }
    }
}
pub(super) fn support(i: &Interface) -> String {
    let mut s = include_str!("validate.h").to_string();
    if i.uses_ownership() {
        s.push_str(&types(i));
        writeln!(
            s,
            "const fh1_runtime {} = {{
    .domain=fh1_domain, .live=fh1_live, .alloc=fh1_alloc, .register_buffer=fh1_register,
    .destroy=fh1_destroy, .validate=fh1_validate, .create=fh1_create, .begin=fh1_begin,
    .end=fh1_end, .context=fh1_context, .close=fh1_close
}};",
            i.runtime_symbol()
        )
        .unwrap();
    }
    writeln!(s, "const unsigned char {} = 1;", i.sentinel).unwrap();
    for t in i.checked() {
        let l = &i.layouts[if t == "StrView" { "u8" } else { t }];
        writeln!(
            s,
            "void {}(const void *ptr, size_t n) {{\nfh1_range(ptr,n,{},{});",
            i.check(t),
            l.size,
            l.align
        )
        .unwrap();
        if t == "StrView" {
            s.push_str("fh1_utf8(ptr,n);\n")
        } else {
            let mut checks = String::new();
            validate(i, t, 0, &mut checks);
            if !checks.is_empty() {
                writeln!(s,"for (size_t j=0; j<n; ++j) {{ const unsigned char *p = (const unsigned char*)ptr + j*{};\n{checks}}}",l.size).unwrap()
            }
        }
        s.push_str("}\n")
    }
    for (n, f) in &i.contract.functions {
        if f.success().transfer() {
            let ty = ty(i, &i.lowered[n].value);
            writeln!(s,"void {}(const void *ptr,size_t n) {{\nif (n!=1) abort();\nfh1_range(ptr,1,sizeof({ty}),_Alignof({ty}));\nconst {ty} *b=ptr;",i.output_check(n)).unwrap();
            i.check_owner(f.success(), "b", &mut s);
            s.push_str("}\n");
        }
        if f.ownership() {
            i.boundary(n, f, &mut s);
        }
    }
    s
}
pub(super) fn bounds(i: &Interface, t: &str, v: &str) -> String {
    if let Some(cases) = i.cases(t) {
        let valid = cases
            .keys()
            .map(|n| format!("{v} == {n}"))
            .collect::<Vec<_>>()
            .join(" || ");
        format!("if (!({valid})) abort();\n")
    } else if matches!(t, "u8" | "i8" | "u16" | "i16" | "bool") {
        format!("if (({}){v} != {v}) abort();\n", ty(i, t))
    } else {
        String::new()
    }
}
fn args(a: Vec<String>) -> String {
    if a.is_empty() { "void".into() } else { a.join(", ") }
}
fn raw_args(i: &Interface, l: &LoweredFunction) -> String {
    args(
        l.params
            .iter()
            .map(|p| {
                let t = ty(i, &p.ty);
                let v = format!("fh1_{}", p.name);
                match p.mode {
                    Mode::Read => format!("const {t} *{v}"),
                    Mode::Take | Mode::Write => format!("{t} *{v}"),
                    Mode::Value => format!("{t} {v}"),
                }
            })
            .collect(),
    )
}

/// The same physical declarations, without system headers, macros, inline
/// functions or compile-time assertions that FFI::cdef cannot parse.
pub(super) fn cdef(i: &Interface) -> String {
    let mut s = String::new();
    let mut seen = BTreeSet::new();
    for n in i.contract.types.keys() {
        declare(i, Header::Cdef, n, &mut seen, &mut s);
    }
    for t in i.validators() {
        writeln!(s, "void {t}(const void *, size_t);").unwrap();
    }
    for l in i.lowered.values() {
        writeln!(s, "{} {}({});", ty(i, &l.returns), l.symbol, raw_args(i, l)).unwrap();
    }
    s
}
impl Generator<'_> {
    pub(super) fn c(&self, lang: Language) -> String {
        if !self.export && lang == Language::C {
            return self.c_header(false);
        }
        self.functions(lang, String::new())
    }
    pub(super) fn c_header(&self, published: bool) -> String {
        self.functions(
            Language::C,
            format!("#pragma once\n{}", header_types(self.i, published)),
        )
    }
    fn functions(&self, lang: Language, mut s: String) -> String {
        let i = self.i;
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let raw_ret = ty(i, &l.returns);
            let mut params = vec![];
            let mut call = vec![];
            let mut before = String::new();
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("fh1_a{j}");
                if p.ty.transfer() {
                    let t = if let Type::Own(r) = &p.ty {
                        ty(i, r)
                    } else {
                        "fa_buffer_v1".into()
                    };
                    params.push(format!("{t} *{a}"));
                    call.push(a);
                } else if let Type::Borrow(r) = &p.ty {
                    params.push(format!("{} {a}", ty(i, r)));
                    call.push(a);
                } else if let Some(t) = p.ty.view() {
                    params.push(format!("const {} *{a}", ty(i, t)));
                    params.push(format!("size_t fh1_n{j}"));
                    if self.export {
                        writeln!(before, "{}({a}, fh1_n{j});", i.check(view_key(&p.ty))).unwrap()
                    }
                    call.push(format!("fh1_n{j} ? {a} : NULL"));
                    call.push(format!("fh1_n{j}"));
                } else {
                    let t = p.ty.pod().unwrap();
                    params.push(format!("{} {a}", ty(i, t)));
                    if i.contract.record(t) {
                        if self.export {
                            writeln!(before, "{}({a}, 1);", i.check(t)).unwrap()
                        }
                        call.push(format!("{}{a}", if self.export { "*" } else { "&" }));
                    } else {
                        if self.export {
                            before.push_str(&bounds(i, t, &a))
                        }
                        call.push(a);
                    }
                }
            }
            let v = ty(i, &l.value);
            let opt = l.optional && !l.presence();
            let ret = if opt {
                "bool".into()
            } else if l.error.is_some() {
                "uint32_t".into()
            } else {
                v.clone()
            };
            let business = business_name(n, l);
            if l.presence() {
                params.push("uint8_t *fh1_present".into());
                before.push_str("uint8_t fh1_has;\n");
                call.push("&fh1_has".into())
            }
            if l.out {
                if l.status() {
                    params.push(format!("{v} *fh1_out"))
                }
                if l.status() || !self.export {
                    writeln!(before, "{v} fh1_value;").unwrap();
                    call.push("&fh1_value".into())
                }
            }
            let params = args(params);
            let raw = format!("{raw_ret} {}({})", l.symbol, raw_args(i, l));
            let callee = if self.export && lang != Language::C {
                let helper = format!("fh1_bridge_{n}");
                writeln!(s, "static {ret} {helper}({params}) {{").unwrap();
                self.bridge(lang, n, &mut s);
                s.push_str("}\n");
                let cpp = matches!(lang, Language::Cpp | Language::ObjCpp);
                if cpp {
                    s.push_str("extern \"C\" ");
                }
                write!(s, "{raw}").unwrap();
                if cpp {
                    s.push_str(" noexcept");
                }
                s.push_str(" {\n");
                if cpp {
                    s.push_str("try {\n");
                }
                if lang != Language::Cpp {
                    s.push_str("@try { @autoreleasepool {\n");
                }
                helper
            } else if self.export {
                writeln!(s,"_Static_assert(_Generic(&{business}, {ret} (*)({params}): 1, default: 0), \"{}.{n}: incompatible signature\");\n{raw} {{",i.module()).unwrap();
                business
            } else {
                writeln!(s, "{raw};\nstatic inline {ret} {}_{business}({params}) {{", i.module()).unwrap();
                l.symbol.clone()
            };
            let call = format!("{callee}({})", call.join(", "));
            s.push_str(&before);
            if l.status() {
                writeln!(s, "uint32_t fh1_status = {call};").unwrap();
                if let Some(e) = &l.error {
                    s.push_str("if (fh1_status) {\n");
                    s.push_str(&bounds(i, e, "fh1_status"));
                    s.push_str("return fh1_status;\n}\n");
                }
                if opt {
                    s.push_str("if (fh1_status > 1) abort();\nif (!fh1_status) return 0;\n")
                }
                if l.presence() {
                    s.push_str("if (fh1_has > 1) abort();\n*fh1_present = fh1_has;\nif (!fh1_has) return 0;\n")
                }
                if l.out {
                    writeln!(s, "{}(&fh1_value,1);\n*fh1_out = fh1_value;", i.output_check(n)).unwrap()
                }
                s.push_str("return fh1_status;\n");
            } else if l.out {
                if self.export {
                    writeln!(s, "{v} fh1_value = {call};").unwrap()
                } else {
                    writeln!(s, "{call};").unwrap()
                }
                writeln!(s, "{}(&fh1_value,1);", i.output_check(n)).unwrap();
                s.push_str(if self.export {
                    "*fh1_out = fh1_value;\n"
                } else {
                    "return fh1_value;\n"
                });
            } else if l.value == "unit" {
                writeln!(s, "{call};").unwrap()
            } else {
                writeln!(s, "{raw_ret} fh1_value = {call};").unwrap();
                s.push_str(&bounds(i, &l.value, "fh1_value"));
                s.push_str("return fh1_value;\n")
            }
            if self.export && matches!(lang, Language::ObjC | Language::ObjCpp) {
                s.push_str("} } @catch (...) { abort(); }\n");
            }
            if self.export && matches!(lang, Language::Cpp | Language::ObjCpp) {
                s.push_str("} catch (...) { std::terminate(); }\n");
            }
            s.push_str("}\n");
        }
        s
    }
}
