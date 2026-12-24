//! MinGW Win64 C-boundary adapter: passes `__int128` by pointer, returns it
//! in `xmm0`, returns 2-field structs via hidden sret, and under GCC passes/returns
//! `_Float16` as `i16`.

use forge::ir::{AbiParam, Linkage, Type, parse::parse_module, print::{module_to_string, sig_to_string}};
use std::borrow::Cow;
use std::fmt::Write;

fn entry(params: &[String]) -> String {
    if params.is_empty() { "block0:".into() } else { format!("block0({}):", params.join(", ")) }
}

pub fn c_fixture(source: &str) -> Cow<'_, str> {
    if super::test_triple() != "x86_64-pc-windows-gnu" {
        return Cow::Borrowed(source);
    }
    let gcc_f16 = super::cc_is_gcc();
    let mut module = parse_module(source).unwrap();
    let mut wrappers = String::new();
    for (decl, body) in module.decls.funcs.iter_mut().zip(&mut module.bodies) {
        let raw = &decl.sig;
        let pair = raw.returns.len() == 2;
        let has = |t: Type| raw.params.iter().chain(&raw.returns).any(|p| p.ty == t);
        let (i128, f16) = (has(Type::I128), gcc_f16 && has(Type::F16));
        if !pair && !i128 && !f16 {
            continue;
        }
        let (name, inner) = (decl.name.clone(), format!("raw_{}", decl.name));
        let mut c = raw.clone();
        for p in &mut c.params {
            if p.ty == Type::I128 {
                *p = AbiParam::new(Type::PTR);
            } else if p.ty == Type::F16 && gcc_f16 {
                *p = AbiParam::new(Type::I16);
            }
        }
        let ret = raw.returns.first().map(|r| r.ty);
        if pair {
            assert_eq!(raw.returns[0].ty.bytes(), 8);
            assert!(matches!(raw.returns[1].ty.bytes(), 4 | 8));
            c.params.insert(0, AbiParam::sret());
            c.returns.clear();
        } else if ret == Some(Type::I128) {
            c.returns[0] = AbiParam::new(Type::V128);
        } else if ret == Some(Type::F16) && gcc_f16 {
            c.returns[0] = AbiParam::new(Type::I16);
        }
        let c_sig = sig_to_string(&c);
        if let Some(body) = body {
            decl.name = inner.clone();
            body.name = inner.clone();
            decl.linkage = Linkage::Local;
            let (mut params, mut args, mut loads) = (Vec::new(), Vec::new(), String::new());
            if pair {
                params.push("out: ptr".into());
            }
            for (i, p) in raw.params.iter().enumerate() {
                if p.ty == Type::I128 {
                    params.push(format!("p{i}: ptr"));
                    writeln!(loads, "  a{i} = load.i128 p{i}").unwrap();
                } else if p.ty == Type::F16 && gcc_f16 {
                    params.push(format!("p{i}: i16"));
                    writeln!(loads, "  a{i} = bitcast.f16 p{i}").unwrap();
                } else {
                    params.push(format!("a{i}: {}", p.ty));
                }
                args.push(format!("a{i}"));
            }
            let results = if pair { "x, y = " } else if ret.is_some() { "x = " } else { "" };
            writeln!(wrappers, "func @{name}{c_sig} export {{\n{}\n{loads}  {results}call @{inner}({})", entry(&params), args.join(", ")).unwrap();
            let tail = if pair {
                "  store x, out\n  store y, out+8\n  return\n}\n"
            } else if ret == Some(Type::I128) {
                "  v = bitcast.v128 x\n  return v\n}\n"
            } else if ret == Some(Type::F16) && gcc_f16 {
                "  v = bitcast.i16 x\n  return v\n}\n"
            } else if ret.is_some() {
                "  return x\n}\n"
            } else {
                "  return\n}\n"
            };
            wrappers.push_str(tail);
        } else if pair {
            assert!(raw.params.is_empty());
            decl.name = inner.clone();
            let raw_sig = sig_to_string(raw);
            writeln!(
                wrappers,
                "decl @{name}{c_sig} import\nfunc @{inner}{raw_sig} local {{\n  ss0 = slot 16 align 8\nblock0:\n  p = stack_addr ss0\n  call @{name}(p)\n  x = load.{} p\n  y = load.{} p+8\n  return x, y\n}}",
                raw.returns[0].ty, raw.returns[1].ty
            )
            .unwrap();
        } else {
            assert!(f16 && !i128, "{name}: no C-side adapter for this signature");
            decl.name = inner.clone();
            let raw_sig = sig_to_string(raw);
            let (mut params, mut args, mut conv) = (Vec::new(), Vec::new(), String::new());
            for (i, p) in raw.params.iter().enumerate() {
                params.push(format!("a{i}: {}", p.ty));
                if p.ty == Type::F16 {
                    writeln!(conv, "  b{i} = bitcast.i16 a{i}").unwrap();
                    args.push(format!("b{i}"));
                } else {
                    args.push(format!("a{i}"));
                }
            }
            let args = args.join(", ");
            writeln!(wrappers, "decl @{name}{c_sig} import\nfunc @{inner}{raw_sig} local {{\n{}\n{conv}", entry(&params)).unwrap();
            match ret {
                Some(Type::F16) => writeln!(wrappers, "  r = call @{name}({args})\n  x = bitcast.f16 r\n  return x\n}}"),
                Some(_) => writeln!(wrappers, "  x = call @{name}({args})\n  return x\n}}"),
                None => writeln!(wrappers, "  call @{name}({args})\n  return\n}}"),
            }
            .unwrap();
        }
    }
    Cow::Owned(module_to_string(&module) + &wrappers)
}
