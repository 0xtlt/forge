//! Swift owns the value surface. Records and union storage always come from
//! the bridging header, never from assumptions about Swift struct layout.
use super::*;

impl Interface {
    pub fn swift_ownership_names(&self) -> impl Iterator<Item = String> + '_ {
        let borrows = self
            .contract
            .types
            .iter()
            .filter(|(_, def)| matches!(def, Definition::Resource))
            .map(|(name, _)| format!("{}Borrow", title(&local(name))));
        ["OwnedBytes", "OwnedString", "OwnedVec"]
            .into_iter()
            .filter(|_| self.uses_ownership())
            .map(String::from)
            .chain(borrows)
    }
}

fn raw(i: &Interface, t: &str) -> String {
    match t {
        "unit" => "Void".into(),
        "bool" => "Bool".into(),
        "usize" => "UInt".into(),
        "isize" => "Int".into(),
        "f32" => "Float".into(),
        "f64" => "Double".into(),
        _ if scalar(t) => format!("{}Int{}", if t.starts_with('u') { "U" } else { "" }, &t[1..]),
        _ if i.cases(t).is_some() => "UInt32".into(),
        _ => c::ty(i, t),
    }
}
fn value(i: &Interface, t: &str) -> String {
    if scalar(t) || t == "unit" {
        raw(i, t)
    } else {
        format!("{}{}", title(i.module()), title(&local(t)))
    }
}
fn decode(i: &Interface, t: &str, x: &str) -> String {
    let v = value(i, t);
    match i.contract.types.get(t) {
        Some(Definition::Enum(_)) => format!("{v}(rawValue: {x})!"),
        Some(Definition::Variant(_)) => format!("{v}(wire: {x})"),
        _ => x.to_owned(),
    }
}
fn encode(i: &Interface, t: &str, x: &str) -> String {
    match i.contract.types.get(t) {
        Some(Definition::Enum(_)) => format!("{x}.rawValue"),
        Some(Definition::Variant(_)) => format!("{x}.wire"),
        _ => x.to_owned(),
    }
}
fn owned(i: &Interface, t: &Type) -> String {
    let m = title(i.module());
    match t {
        Type::Own(r) | Type::Borrow(r) => value(i, r),
        Type::OwnedString => format!("{m}OwnedString"),
        Type::OwnedBytes => format!("{m}OwnedBytes"),
        _ => format!("{m}OwnedVec<{}>", raw(i, t.element().unwrap())),
    }
}
fn types(g: &Generator<'_>, s: &mut String) {
    let i = g.i;
    if i.uses_ownership() {
        if g.bindings.is_none() {
            s.push_str(include_str!("ownership.swift"));
        }
        let m = title(i.module());
        writeln!(s, "typealias {m}OwnedVec<T> = _FH1OwnedVec<T>\ntypealias {m}OwnedBytes = _FH1OwnedBytes\ntypealias {m}OwnedString = _FH1OwnedString").unwrap();
    }
    for (n, d) in &i.contract.types {
        let v = value(i, n);
        if let Some((module, original)) = g.alias(n) {
            let from = format!("{}{}", title(module), title(original));
            writeln!(s, "typealias {v} = {from}").unwrap();
            if matches!(d, Definition::Resource) {
                writeln!(s, "typealias {v}Borrow = {from}Borrow").unwrap();
            }
            continue;
        }
        let r = raw(i, n);
        match d {
            Definition::Resource => {
                s.push_str(
                    &include_str!("resource.swift")
                        .replace("RESOURCE", &v)
                        .replace("TAG", &i.tag(n)),
                );
            }
            Definition::Record(_) => writeln!(s, "typealias {v} = {r}").unwrap(),
            Definition::Enum(cases) => {
                writeln!(s, "enum {v}: UInt32, Error {{").unwrap();
                for (tag, k) in cases {
                    writeln!(s, "case `{k}` = {tag}").unwrap();
                }
                s.push_str("}\n");
            }
            Definition::Variant(cases) => {
                writeln!(s, "enum {v} {{").unwrap();
                let mut from = String::new();
                let mut to = String::new();
                for (tag, case) in cases {
                    let k = &case.name;
                    if let Some(t) = &case.payload {
                        let t = t.pod().unwrap();
                        writeln!(s, "case `{k}`({})", value(i, t)).unwrap();
                        writeln!(
                            from,
                            "case {tag}: self = .{k}({})",
                            decode(i, t, &format!("wire.payload.{k}"))
                        )
                        .unwrap();
                        writeln!(
                            to,
                            "case .{k}(let v): x.tag = {tag}; x.payload.{k} = {}",
                            encode(i, t, "v")
                        )
                        .unwrap();
                    } else {
                        writeln!(s, "case `{k}`").unwrap();
                        writeln!(from, "case {tag}: self = .{k}").unwrap();
                        writeln!(to, "case .{k}: x.tag = {tag}").unwrap();
                    }
                }
                writeln!(s,"init(wire: {r}) {{ switch wire.tag {{\n{from}default: fatalError(\"invalid {v}\")\n}} }}\nvar wire: {r} {{ var x = {r}(); switch self {{\n{to}}}; return x }}\n}}").unwrap();
            }
        }
    }
}

impl Generator<'_> {
    pub(super) fn swift(&self) -> String {
        let i = self.i;
        let mut s = String::new();
        types(self, &mut s);
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let mut params = vec![];
            let mut args = vec![];
            let mut before = String::new();
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("a{j}");
                if p.ty.transfer() {
                    let v = owned(i, &p.ty);
                    params.push(v.clone());
                    if self.export {
                        let op = if p.ty.element().is_some() {
                            "fh1_move"
                        } else {
                            "fh1_take"
                        };
                        args.push(format!("{v}(adopting: {op}({a}!))"));
                    } else {
                        writeln!(before, "var moved{j}={a}.take()").unwrap();
                        args.push(format!("&moved{j}"));
                    }
                } else if matches!(p.ty, Type::Borrow(_)) {
                    let v = owned(i, &p.ty);
                    if self.export {
                        params.push(format!("{v}Borrow"));
                        args.push(format!("{v}Borrow(handle:{a})"));
                    } else {
                        params.push(format!("some _FH1Borrowable<{v}>"));
                        writeln!(before, "let loan{j}={a}._fh1Borrow\nlet handle{j}=loan{j}.owner?.begin() ?? loan{j}.handle\ndefer {{ loan{j}.owner?.end() }}").unwrap();
                        args.push(format!("handle{j}"));
                    }
                } else if let Some(t) = p.ty.view() {
                    let v = format!("UnsafeBufferPointer<{}>", raw(i, t));
                    params.push(v);
                    if self.export {
                        writeln!(before, "{}({a}, Int(n{j}))", i.check(view_key(&p.ty))).unwrap();
                        args.push(format!(
                            "UnsafeBufferPointer(start: n{j} == 0 ? nil : {a}, count: Int(n{j}))"
                        ));
                    } else {
                        args.extend([
                            format!("{a}.isEmpty ? nil : {a}.baseAddress"),
                            format!("UInt({a}.count)"),
                        ]);
                    }
                } else {
                    let t = p.ty.pod().unwrap();
                    params.push(value(i, t));
                    if i.contract.record(t) {
                        if self.export {
                            writeln!(before, "{}({a}, 1)", i.check(t)).unwrap();
                            args.push(decode(i, t, &format!("{a}!.pointee")));
                        } else {
                            writeln!(before, "var v{j} = {}", encode(i, t, &a)).unwrap();
                            args.push(format!("&v{j}"));
                        }
                    } else if t == "bool" {
                        if self.export {
                            writeln!(before, "precondition({a} <= 1)").unwrap();
                        }
                        args.push(if self.export {
                            format!("{a} != 0")
                        } else {
                            format!("{a} ? 1 : 0")
                        });
                    } else if i.cases(t).is_none() && i.contract.widen(t) != t {
                        args.push(format!(
                            "{}({a})",
                            if self.export {
                                raw(i, t)
                            } else {
                                raw(i, &i.contract.widen(t))
                            }
                        ));
                    } else {
                        args.push(if self.export {
                            decode(i, t, &a)
                        } else {
                            encode(i, t, &a)
                        });
                    }
                }
            }
            let v = if f.success().transfer() {
                owned(i, f.success())
            } else {
                value(i, &l.value)
            };
            let ret = format!("{}{}", v, if l.optional { "?" } else { "" });
            let throws = l
                .error
                .as_ref()
                .map(|e| format!(" throws({})", value(i, e)))
                .unwrap_or_default();
            let sym = &l.symbol;
            if self.export {
                let physical = join(l.params.iter().map(|p| {
                    let t = raw(i, &p.ty);
                    let ty = match p.mode {
                        Mode::Value => t,
                        Mode::Read => format!("UnsafePointer<{t}>?"),
                        Mode::Take | Mode::Write => format!("UnsafeMutablePointer<{t}>?"),
                    };
                    format!("_ {}: {ty}", p.name)
                }));
                writeln!(s,"#if compiler(>=6.3)\n@c({sym})\n#else\n@_cdecl(\"{sym}\")\n#endif\npublic func fh1_export_{n}({physical}) -> {} {{",raw(i,&l.returns)).unwrap();
                writeln!(
                    s,
                    "let checked: ({}){throws} -> {ret} = `{n}`\n{before}",
                    params.join(", ")
                )
                .unwrap();
                if l.error.is_some() {
                    s.push_str("do {\n");
                }
                if l.value != "unit" {
                    s.push_str("let result = ");
                }
                if l.error.is_some() {
                    s.push_str("try ");
                }
                writeln!(s, "checked({})", args.join(", ")).unwrap();
                if l.presence() {
                    s.push_str("present!.initialize(to: result == nil ? 0 : 1)\n");
                }
                if l.optional {
                    s.push_str("guard let result else { return 0 }\n");
                }
                let v = if f.success().transfer() {
                    "result.take()".into()
                } else {
                    encode(i, &l.value, "result")
                };
                if l.out {
                    writeln!(s, "out!.initialize(to: {v})").unwrap();
                }
                if l.status() {
                    writeln!(s, "return {}", u8::from(l.error.is_none())).unwrap();
                } else if !l.out && l.value != "unit" {
                    if l.value == "bool" {
                        s.push_str("return result ? 1 : 0\n");
                    } else {
                        writeln!(s, "return {}({v})", raw(i, &l.returns)).unwrap();
                    }
                }
                if l.error.is_some() {
                    s.push_str("} catch { return error.rawValue }\n");
                }
            } else {
                let params = join(params.iter().enumerate().map(|(j, t)| format!("_ a{j}: {t}")));
                writeln!(
                    s,
                    "@inline(__always) func {}{}({params}){throws} -> {ret} {{\n{before}",
                    i.module(),
                    title(n)
                )
                .unwrap();
                if l.presence() {
                    s.push_str("var has: UInt8 = 0\n");
                    args.push("&has".into());
                }
                if l.out {
                    writeln!(s, "var result = {}()", raw(i, &l.value)).unwrap();
                    args.push("&result".into());
                }
                if l.returns != "unit" {
                    s.push_str("let status = ");
                }
                writeln!(s, "{sym}({})", args.join(", ")).unwrap();
                if let Some(e) = &l.error {
                    writeln!(s, "if status != 0 {{ throw {}(rawValue: status)! }}", value(i, e)).unwrap();
                }
                if l.optional {
                    let flag = if l.presence() { "has" } else { "status" };
                    writeln!(s, "if {flag} == 0 {{ return nil }}\nprecondition({flag} == 1)").unwrap();
                }
                if l.out {
                    writeln!(
                        s,
                        "{}(&result, 1)\nreturn {}",
                        i.output_check(n),
                        if f.success().transfer() {
                            format!("{v}(adopting: result)")
                        } else {
                            decode(i, &l.value, "result")
                        }
                    )
                    .unwrap();
                } else if l.value == "bool" {
                    s.push_str("precondition(status <= 1)\nreturn status != 0\n");
                } else if l.value != "unit" {
                    let v = decode(i, &l.value, "status");
                    if i.cases(&l.value).is_some() {
                        writeln!(s, "return {v}").unwrap();
                    } else {
                        writeln!(s, "return {}({v})", raw(i, &l.value)).unwrap();
                    }
                }
            }
            s.push_str("}\n");
        }
        s
    }
}
