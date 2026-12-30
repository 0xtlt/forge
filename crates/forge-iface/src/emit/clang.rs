//! C++ and Objective-C adapters share the C emitter's physical conversions.
//! User functions see native views and results on either side of that layer.
use super::*;

pub fn title(name: &str) -> String {
    name.split('_')
        .filter(|w| !w.is_empty())
        .map(|w| w[..1].to_ascii_uppercase() + &w[1..])
        .collect()
}
fn view(i: &Interface, t: &Type, cpp: bool) -> String {
    let elt = c::ty(i, t.view().unwrap());
    if !cpp {
        return format!("FH{}{}View", title(i.module()), title(view_key(t)));
    }
    if *t == Type::StrView {
        "std::string_view".into()
    } else {
        format!("std::span<const {elt}>")
    }
}

pub(super) fn types(i: &Interface, lang: Language) -> String {
    let mut s = String::from("#pragma once\n");
    s.push_str(&i.c_types());
    if lang != Language::ObjC {
        s = s
            .replace("_Static_assert", "static_assert")
            .replace("_Alignof", "alignof");
    }
    let m = i.module();
    if lang == Language::Cpp {
        s.push_str(
            "#include <exception>\n#include <expected>\n#include <optional>\n#include <span>\n#include <string_view>\n",
        );
        if i.uses_ownership() {
            s.push_str(include_str!("ownership.hpp"));
        }
        writeln!(s, "namespace {m} {{").unwrap();
        if i.uses_ownership() {
            s.push_str("using OwnedBytes = fh1::Buffer<uint8_t>; using OwnedString = fh1::Buffer<uint8_t,true>; template<typename T> using OwnedVec = fh1::Buffer<T>;\n");
        }
        for (n, d) in &i.contract.types {
            let name = local(n);
            let raw = c::ty(i, n);
            if matches!(d, Definition::Resource) {
                writeln!(s, "using {name} = fh1::Owner<{raw}_TYPE>;").unwrap();
                writeln!(s, "using {name}Borrow = ::{raw};").unwrap();
                continue;
            }
            writeln!(s, "using {name} = ::{raw};").unwrap();
            // Imported case names already name macros in the owner's C header.
            if n.contains('.') {
                continue;
            }
            match d {
                Definition::Enum(cases) => {
                    for k in cases.values() {
                        writeln!(s, "inline constexpr {name} {name}_{k} = {raw}_{k};").unwrap();
                    }
                }
                Definition::Variant(cases) => {
                    for case in cases.values() {
                        let k = &case.name;
                        let arg = case
                            .payload
                            .as_ref()
                            .map(|t| format!("{} v", c::ty(i, t.pod().unwrap())))
                            .unwrap_or_default();
                        let set = if arg.is_empty() {
                            String::new()
                        } else {
                            format!("x.payload.{k}=v;")
                        };
                        writeln!(s,"inline {name} {name}_{k}({arg}) noexcept {{ {name} x{{}}; x.tag={raw}_{k}; {set} return x; }}").unwrap();
                    }
                }
                _ => {}
            }
        }
        s.push_str("}\n");
    } else {
        s.push_str("#import <Foundation/Foundation.h>\n");
        if i.uses_ownership() {
            s.push_str(include_str!("ownership_objc.h"));
        }
        if lang == Language::ObjCpp {
            s.push_str("#include <exception>\n");
        }
        writeln!(s, "static NSString *const FH{}ErrorDomain = @\"{}\";", title(m), i.id).unwrap();
        let mut seen = BTreeSet::new();
        for p in i.contract.functions.values().flat_map(|f| &f.params) {
            if let Some(t) = p.ty.view() {
                let name = view(i, &p.ty, false);
                if seen.insert(name.clone()) {
                    writeln!(
                        s,
                        "typedef struct {{ const {} *data; size_t count; }} {name};",
                        c::ty(i, t)
                    )
                    .unwrap();
                }
            }
        }
    }
    s
}
fn value(i: &Interface, t: &str, cpp: bool) -> String {
    if !cpp && t == "bool" {
        "BOOL".into()
    } else {
        c::ty(i, t)
    }
}
fn owner(i: &Interface, t: &Type, cpp: bool) -> String {
    if !cpp {
        return "FH1Owner *".into();
    }
    let m = i.module();
    match t {
        Type::Own(n) | Type::Borrow(n) => format!("{m}::{}", local(n)),
        Type::OwnedString => format!("{m}::OwnedString"),
        Type::OwnedBytes => format!("{m}::OwnedBytes"),
        _ => format!("{m}::OwnedVec<{}>", c::ty(i, t.element().unwrap())),
    }
}
fn adopt(i: &Interface, t: &Type, cpp: bool, v: &str) -> String {
    if cpp {
        format!("{}({v})", owner(i, t, cpp))
    } else {
        let k = if matches!(t, Type::Own(_)) { "Handle" } else { "Buffer" };
        format!("[[FH1Owner alloc] initWith{k}:{v}]")
    }
}
fn take(t: &Type, cpp: bool, v: &str) -> String {
    if cpp {
        format!("({v}).take()")
    } else if matches!(t, Type::Own(_)) {
        format!("[{v} takeHandle]")
    } else {
        format!("[{v} takeBuffer]")
    }
}
fn signature(i: &Interface, n: &str, cpp: bool, export: bool) -> (String, Vec<String>) {
    let l = &i.lowered[n];
    let mut params = vec![];
    for (j, p) in i.contract.functions[n].params.iter().enumerate() {
        let t = if p.ty.transfer() {
            owner(i, &p.ty, cpp)
        } else if let Type::Borrow(r) = &p.ty {
            if export {
                c::ty(i, r)
            } else if cpp {
                format!("fh1::Borrow<{}_TYPE>", c::ty(i, r))
            } else {
                "FH1Owner *".into()
            }
        } else if p.ty.view().is_some() {
            view(i, &p.ty, cpp)
        } else {
            value(i, p.ty.pod().unwrap(), cpp)
        };
        params.push(format!("{t} fh1_a{j}"));
    }
    let mut ret = if i.contract.functions[n].success().transfer() {
        owner(i, i.contract.functions[n].success(), cpp)
    } else {
        value(i, &l.value, cpp)
    };
    if cpp {
        if l.optional {
            ret = format!("std::optional<{ret}>")
        }
        if let Some(e) = &l.error {
            ret = format!("std::expected<{ret}, {}>", c::ty(i, e))
        }
    } else if l.status() {
        if l.presence() {
            params.push("BOOL *fh1_present".into())
        }
        if l.out {
            params.push(format!("{ret} *fh1_out"))
        }
        if l.error.is_some() {
            params.push("NSError * _Nullable __autoreleasing * _Nullable fh1_error".into())
        }
        ret = "BOOL".into();
    }
    (ret, params)
}

impl Generator<'_> {
    pub(super) fn clang(&self, lang: Language) -> String {
        let cpp = lang == Language::Cpp;
        let portable = |s: String| {
            if lang == Language::ObjC {
                s
            } else {
                s.replace("_Static_assert", "static_assert")
                    .replace("_Alignof", "alignof")
            }
        };
        if self.export {
            return portable(self.c(lang));
        }
        let i = self.i;
        let m = i.module();
        let mut s = types(i, lang);
        if !cpp {
            s.insert_str(
                0,
                "#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Wnullability-completeness\"\n",
            );
        }
        // Only the wire declarations use C linkage.
        s.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n");
        s.push_str(&self.c(lang));
        s.push_str("#ifdef __cplusplus\n}\n#endif\n");
        if cpp {
            writeln!(s, "namespace {m} {{").unwrap();
        }
        for (n, f) in &i.contract.functions {
            let l = &i.lowered[n];
            let (ret, params) = signature(i, n, cpp, self.export);
            let name = if cpp {
                n.clone()
            } else {
                format!("FH{}{}", title(m), title(n))
            };
            writeln!(
                s,
                "static inline {ret} {name}({}) {{",
                if params.is_empty() {
                    "void".into()
                } else {
                    params.join(", ")
                }
            )
            .unwrap();
            let mut args = vec![];
            for (j, p) in f.params.iter().enumerate() {
                let a = format!("fh1_a{j}");
                if p.ty.transfer() {
                    if cpp {
                        args.push(format!("{a}.wire()"));
                    } else {
                        let ty = if p.ty.element().is_some() {
                            "fa_buffer_v1"
                        } else {
                            "uint64_t"
                        };
                        writeln!(s, "{ty} moved{j}={};", take(&p.ty, false, &a)).unwrap();
                        args.push(format!("&moved{j}"));
                    }
                } else if matches!(p.ty, Type::Borrow(_)) {
                    if cpp {
                        args.push(format!("{a}.handle"));
                    } else {
                        writeln!(s, "__attribute__((cleanup(fh1_end_loan))) FH1Owner *loan{j}={a};").unwrap();
                        args.push(format!("[loan{j} beginBorrow]->handle"));
                    }
                } else if p.ty.view().is_some() {
                    if cpp {
                        args.push(if p.ty == Type::StrView {
                            format!("reinterpret_cast<const uint8_t*>({a}.data())")
                        } else {
                            format!("{a}.data()")
                        });
                        args.push(format!("{a}.size()"));
                    } else {
                        args.extend([format!("{a}.data"), format!("{a}.count")]);
                    }
                } else if !cpp && p.ty == Type::Value("bool".into()) {
                    args.push(format!("({a} != NO)"))
                } else {
                    args.push(a)
                }
            }
            if l.presence() {
                s.push_str("uint8_t present;\n");
                args.push("&present".into());
            }
            if l.status() && l.out {
                writeln!(s, "{} result;", c::ty(i, &l.value)).unwrap();
                args.push("&result".into());
            }
            let call = format!("::{m}_{}({})", c::business_name(n, l), args.join(", "));
            let call = if cpp { &call[..] } else { &call[2..] };
            if !l.status() && f.success().transfer() {
                writeln!(s, "return {};", adopt(i, f.success(), cpp, call)).unwrap();
            } else if !l.status() {
                let prefix = if l.value == "unit" { "" } else { "return " };
                writeln!(s, "{prefix}{call};").unwrap();
            } else {
                writeln!(s, "uint32_t status={call};").unwrap();
                if l.error.is_some() {
                    if cpp {
                        s.push_str("if (status) return std::unexpected(status);\n");
                    } else {
                        writeln!(s,"if (status) {{ if (fh1_error) *fh1_error=[NSError errorWithDomain:FH{}ErrorDomain code:status userInfo:nil]; return NO; }}",title(m)).unwrap();
                    }
                }
                if l.optional {
                    let flag = if l.presence() { "present" } else { "status" };
                    if cpp {
                        writeln!(s, "if (!{flag}) return std::nullopt;").unwrap();
                    } else if l.presence() {
                        s.push_str("*fh1_present=present; if (!present) return YES;\n");
                    } else {
                        s.push_str("if (!status) return NO;\n");
                    }
                }
                if f.success().transfer() {
                    let v = adopt(i, f.success(), cpp, "result");
                    if cpp {
                        writeln!(s, "return {v};").unwrap();
                    } else {
                        writeln!(s, "*fh1_out={v}; return YES;").unwrap();
                    }
                } else if cpp {
                    s.push_str(if l.out { "return result;\n" } else { "return {};\n" });
                } else {
                    if l.out {
                        s.push_str("*fh1_out=result;\n");
                    }
                    s.push_str("return YES;\n");
                }
            }
            s.push_str("}\n");
        }
        if cpp {
            s.push_str("}\n");
        }
        if !cpp {
            s.push_str("#pragma clang diagnostic pop\n");
        }
        portable(s)
    }

    /// Convert a typed business function to the local C adapter signature.
    pub(super) fn bridge(&self, lang: Language, n: &str, s: &mut String) {
        let cpp = lang == Language::Cpp;
        let i = self.i;
        let l = &i.lowered[n];
        let success = i.contract.functions[n].success();
        let (ret, params) = signature(i, n, cpp, self.export);
        let params = if params.is_empty() {
            "void".into()
        } else {
            params.join(", ")
        };
        writeln!(s, "{ret} (*fh1_checked)({params}) = &{n};").unwrap();
        let mut args = vec![];
        for (j, p) in i.contract.functions[n].params.iter().enumerate() {
            let a = format!("fh1_a{j}");
            if p.ty.transfer() {
                let op = if p.ty.element().is_some() {
                    "fh1_move"
                } else {
                    "fh1_take"
                };
                args.push(adopt(i, &p.ty, cpp, &format!("{op}({a})")));
            } else if p.ty.view().is_some() {
                let t = view(i, &p.ty, cpp);
                let ptr = if cpp && p.ty == Type::StrView {
                    format!("reinterpret_cast<const char*>({a})")
                } else {
                    a
                };
                args.push(if cpp {
                    format!("(fh1_n{j} ? {t}({ptr},fh1_n{j}) : {t}{{}})")
                } else {
                    format!("({t}){{{ptr},fh1_n{j}}}")
                });
            } else {
                args.push(a)
            }
        }
        if !cpp && l.status() {
            if l.presence() {
                s.push_str("BOOL present;\n");
                args.push("&present".into());
            }
            if l.out {
                let ty = if success.transfer() {
                    owner(i, success, false)
                } else {
                    value(i, &l.value, false)
                };
                writeln!(s, "{ty} result;").unwrap();
                args.push("&result".into());
            }
            if l.error.is_some() {
                s.push_str("NSError *failure=nil;\n");
                args.push("&failure".into());
            }
        }
        let call = format!("fh1_checked({})", args.join(", "));
        if !l.status() && success.transfer() {
            writeln!(s, "return {};", take(success, cpp, &call)).unwrap();
            return;
        }
        if !l.status() {
            let prefix = if l.value == "unit" { "" } else { "return " };
            writeln!(s, "{prefix}{call};").unwrap();
            return;
        }
        if cpp {
            writeln!(s, "auto result={call};").unwrap();
            let mut v = "result";
            if l.error.is_some() {
                s.push_str("if (!result) { if (!result.error()) abort(); return result.error(); }\n");
                v = "(*result)";
            }
            if l.optional {
                if l.presence() {
                    writeln!(s, "*fh1_present={v}.has_value();").unwrap();
                }
                writeln!(s, "if (!{v}) return 0;").unwrap();
            }
            if l.out {
                let raw = format!("{}{v}", if l.optional { "*" } else { "" });
                let result = if success.transfer() {
                    take(success, true, &raw)
                } else {
                    raw
                };
                writeln!(s, "*fh1_out={result};").unwrap();
            }
        } else {
            writeln!(s, "if (!{call}) {{").unwrap();
            if l.error.is_some() {
                writeln!(s,"if (![failure.domain isEqualToString:FH{}ErrorDomain] || failure.code <= 0 || failure.code > INT32_MAX) abort(); return (uint32_t)failure.code;",title(i.module())).unwrap();
            } else {
                s.push_str("return false;\n");
            }
            s.push_str("}\n");
            if l.presence() {
                s.push_str("*fh1_present=(present != NO); if (!present) return 0;\n");
            }
            if l.out {
                let result = if success.transfer() {
                    take(success, false, "result")
                } else {
                    "result".into()
                };
                writeln!(s, "*fh1_out={result};").unwrap();
            }
        }
        writeln!(s, "return {};", u8::from(l.error.is_none())).unwrap();
    }
}
