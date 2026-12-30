use super::*;

fn ty(t: &str) -> String {
    if t == "unit" { "void".into() } else { local(t) }
}
fn decode(i: &Interface, t: &str, v: &str) -> String {
    if t == "bool" {
        format!("switch ({v}) {{ 0 => false, 1 => true, else => @trap() }}")
    } else if let Some(cases) = i.cases(t) {
        let arms = join(cases.iter().map(|(n, k)| format!("{n} => {}.{k}", ty(t))));
        format!("switch ({v}) {{ {arms}, else => @trap() }}")
    } else if matches!(t, "u8" | "i8" | "u16" | "i16") {
        format!("@as({t}, @intCast({v}))")
    } else {
        v.into()
    }
}
fn encode(i: &Interface, t: &str, v: &str) -> String {
    if t == "bool" {
        format!("@intFromBool({v})")
    } else if i.cases(t).is_some() {
        format!("@intFromEnum({v})")
    } else {
        v.into()
    }
}
fn owned(t: &Type) -> String {
    match t {
        Type::Own(n) => format!("Own({})", ty(n)),
        Type::OwnedString => "OwnedString".into(),
        Type::OwnedBytes => "OwnedBytes".into(),
        _ => format!("OwnedVec({})", ty(t.element().unwrap())),
    }
}
impl Generator<'_> {
    pub(super) fn zig(&self) -> String {
        let i = self.i;
        let mut s = String::new();
        if i.uses_ownership() {
            if self.bindings.is_some() {
                for name in [
                    "fa_buffer_v1",
                    "OwnedBytes",
                    "OwnedString",
                    "OwnedVec",
                    "Own",
                    "Borrow",
                    "fh1_live",
                    "fh1_domain",
                ] {
                    writeln!(s, "pub const {name} = @import(\"root\").fh1_ownership.{name};").unwrap();
                }
            } else {
                s.push_str(include_str!("ownership.zig"));
            }
        }
        for (n, d) in &i.contract.types {
            let name = ty(n);
            if let Some((module, original)) = self.alias(n) {
                writeln!(s, "pub const {name} = @import(\"root\").{module}.{original};").unwrap();
                if matches!(d, Definition::Enum(_)) {
                    writeln!(s, "pub const {name}Error = @import(\"root\").{module}.{original}Error;").unwrap();
                }
                continue;
            }
            match d {
                Definition::Resource => {
                    writeln!(s, "pub const {name}=struct {{pub const tag:u64={};}};", i.tag(n)).unwrap();
                    continue;
                }
                Definition::Record(fields) => {
                    writeln!(s, "pub const {name} = extern struct {{").unwrap();
                    for f in fields {
                        writeln!(s, "{}: {},", f.name, ty(f.ty.pod().unwrap())).unwrap()
                    }
                    s.push_str("};\n");
                    for (f, o) in fields.iter().zip(&i.layouts[n].offsets) {
                        writeln!(
                            s,
                            "comptime {{ if (@offsetOf({name}, \"{}\") != {o}) @compileError(\"fh1 offset\"); }}",
                            f.name
                        )
                        .unwrap()
                    }
                }
                Definition::Variant(cases) => {
                    writeln!(s, "pub const {name} = extern struct {{\ntag: u32,").unwrap();
                    if i.layouts[n].offsets.len() > 1 {
                        s.push_str("payload: extern union {\n");
                        for c in cases.values() {
                            if let Some(t) = &c.payload {
                                writeln!(s, "{}: {},", c.name, ty(t.pod().unwrap())).unwrap();
                            }
                        }
                        s.push_str("},\n");
                        writeln!(
                            s,
                            "comptime {{ if (@offsetOf(@This(), \"payload\") != {}) @compileError(\"fh1 payload\"); }}",
                            i.layouts[n].offsets[1]
                        )
                        .unwrap();
                    }
                    for (tag, case) in cases {
                        let k = &case.name;
                        if let Some(t) = &case.payload {
                            writeln!(
                                s,
                                "pub fn {k}(v: {}) @This() {{ return .{{.tag={tag},.payload=.{{.{k}=v}}}}; }}",
                                ty(t.pod().unwrap())
                            )
                            .unwrap();
                        } else {
                            let init = if i.layouts[n].offsets.len() > 1 {
                                ",.payload=undefined"
                            } else {
                                ""
                            };
                            writeln!(s, "pub fn {k}() @This() {{ return .{{.tag={tag}{init}}}; }}").unwrap();
                        }
                    }
                    s.push_str("};\n");
                }
                Definition::Enum(cases) => {
                    writeln!(s, "pub const {name} = enum(u32) {{").unwrap();
                    for (v, k) in cases {
                        writeln!(s, "{k} = {v},").unwrap()
                    }
                    writeln!(
                        s,
                        "}};\npub const {name}Error = error{{ {} }};",
                        join(cases.values().cloned())
                    )
                    .unwrap()
                }
            }
            let l = &i.layouts[n];
            writeln!(
                s,
                "comptime {{ if (@sizeOf({name}) != {} or @alignOf({name}) != {}) @compileError(\"fh1 layout\"); }}",
                l.size, l.align
            )
            .unwrap();
        }
        for t in i.validators() {
            writeln!(s, "extern fn {}(?*const anyopaque, usize) void;", t).unwrap()
        }
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let raw = join(l.params.iter().map(|p| {
                format!(
                    "fh1_{}: {}{}",
                    p.name,
                    match p.mode {
                        Mode::Read => "?[*]const ",
                        Mode::Take | Mode::Write => "*",
                        Mode::Value => "",
                    },
                    ty(&p.ty)
                )
            }));
            let sig = format!("fn {}({raw}) {}", l.symbol, ty(&l.returns));
            let mut params = vec![];
            let mut call = vec![];
            let mut before = String::new();
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("fh1_a{j}");
                if p.ty.transfer() {
                    let v = owned(&p.ty);
                    params.push(format!("{a}: *{v}"));
                    if self.export {
                        let empty = if p.ty.element().is_some() { ".{}" } else { "0" };
                        writeln!(
                            before,
                            "var fh1_v{j}={v}{{.raw={a}.*}}; {a}.*={empty}; defer fh1_v{j}.deinit();"
                        )
                        .unwrap();
                        call.push(format!("&fh1_v{j}"));
                    } else {
                        call.push(format!("&{a}.raw"));
                    }
                } else if let Type::Borrow(r) = &p.ty {
                    let r = ty(r);
                    if self.export {
                        params.push(format!("{a}: Borrow({r})"));
                        call.push(format!(".{{.raw={a}}}"));
                    } else {
                        params.push(format!("{a}: anytype"));
                        call.push(format!("Borrow({r}).handle({a})"));
                    }
                } else if let Some(t) = p.ty.view() {
                    params.push(format!("{a}: []const {}", ty(t)));
                    if self.export {
                        writeln!(before, "{}({a}, fh1_n{j});", i.check(view_key(&p.ty))).unwrap();
                        call.push(format!("if (fh1_n{j} == 0) &.{{}} else {a}.?[0..fh1_n{j}]"));
                    } else {
                        call.push(format!("if ({a}.len == 0) null else {a}.ptr"));
                        call.push(format!("{a}.len"))
                    }
                } else {
                    let t = p.ty.pod().unwrap();
                    params.push(format!("{a}: {}", ty(t)));
                    if i.contract.record(t) {
                        if self.export {
                            writeln!(before, "{}({a}, 1);", i.check(t)).unwrap()
                        }
                        call.push(if self.export {
                            format!("{a}.?[0]")
                        } else {
                            format!("@ptrCast(&{a})")
                        });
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
                ret = format!("?{ret}")
            }
            if let Some(e) = &l.error {
                ret = format!("{}Error!{ret}", ty(e))
            }
            if self.export {
                let args = join(params.iter().map(|p| p.split_once(": ").unwrap().1.into()));
                writeln!(s,"export {sig} {{\nconst fh1_checked = @import(\"root\").implementation.{n};\nif (@TypeOf(fh1_checked) != fn({args}) {ret}) @compileError(\"{n}: incompatible signature\");\n{before}").unwrap();
                if l.value != "unit" {
                    s.push_str("const fh1_value = ")
                }
                write!(s, "fh1_checked({})", call.join(", ")).unwrap();
                if let Some(e) = &l.error {
                    let arms = join(i.cases(e).unwrap().iter().map(|(v, k)| format!("error.{k} => {v}")));
                    write!(s, " catch |fh1_err| return switch (fh1_err) {{ {arms} }}").unwrap()
                }
                s.push_str(";\n");
                if l.presence() {
                    s.push_str("fh1_present.* = @intFromBool(fh1_value != null);\n")
                }
                if f.success().transfer() {
                    let v = if l.optional {
                        "(fh1_value orelse return 0)"
                    } else {
                        "fh1_value"
                    };
                    writeln!(s, "fh1_out.*={v}.raw;").unwrap();
                } else if l.optional {
                    s.push_str("fh1_out.* = fh1_value orelse return 0;\n")
                } else if l.out {
                    s.push_str("fh1_out.* = fh1_value;\n")
                }
                if l.status() {
                    s.push_str(if l.optional && !l.presence() {
                        "return 1;\n"
                    } else {
                        "return 0;\n"
                    })
                } else if !l.out && l.value != "unit" {
                    writeln!(s, "return {};", encode(i, &l.value, "fh1_value")).unwrap()
                }
            } else {
                writeln!(s, "extern {sig};\npub fn {n}({}) {ret} {{", params.join(", ")).unwrap();
                if l.presence() {
                    s.push_str("var fh1_has: u8 = undefined;\n");
                    call.push("&fh1_has".into())
                }
                if l.out {
                    writeln!(s, "var fh1_out: {} = undefined;", ty(&l.value)).unwrap();
                    call.push("&fh1_out".into());
                }
                if l.returns != "unit" {
                    s.push_str("const fh1_raw = ")
                }
                writeln!(s, "{}({});", l.symbol, call.join(", ")).unwrap();
                if let Some(e) = &l.error {
                    let arms = join(
                        i.cases(e)
                            .unwrap()
                            .iter()
                            .map(|(v, k)| format!("{v} => return error.{k}")),
                    );
                    writeln!(s, "switch (fh1_raw) {{ 0 => {{}}, {arms}, else => @trap() }}").unwrap()
                }
                if l.optional {
                    let flag = if l.presence() { "fh1_has" } else { "fh1_raw" };
                    writeln!(s, "if ({flag} == 0) return null;\nif ({flag} != 1) @trap();").unwrap();
                }
                if l.out {
                    let result = if f.success().transfer() {
                        ".{.raw=fh1_out}"
                    } else {
                        "fh1_out"
                    };
                    writeln!(s, "{}(&fh1_out,1);\nreturn {result};", i.output_check(n)).unwrap()
                } else if l.value != "unit" {
                    writeln!(s, "return {};", decode(i, &l.value, "fh1_raw")).unwrap()
                }
            }
            s.push_str("}\n")
        }
        s
    }
}
