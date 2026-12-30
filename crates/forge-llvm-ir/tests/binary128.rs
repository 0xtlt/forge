//! End-to-end binary128 translation through both native backends.

use forge::{CompileOptions, OptLevel};
use forge_llvm_ir::{LowerError, LowerOptions, ReasonKind, lower_module, parse_module};
use object::{Object, ObjectSymbol};

const TARGETS: &[(&str, &str)] = &[
    ("arm64-apple-macosx15.0.0", "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"),
    ("aarch64-unknown-linux-gnu", "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"),
    ("x86_64-unknown-linux-gnu", "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"),
];

fn try_compile(triple: &str, layout: &str, body: &str, opt_level: OptLevel, options: &LowerOptions) -> Result<Vec<u8>, LowerError> {
    let source = format!("target datalayout = \"{layout}\"\ntarget triple = \"{triple}\"\n{body}");
    let ast = parse_module(&source).unwrap();
    let lowered = lower_module(&ast, options)?;
    forge_ir::verify::verify_module(&lowered.module).unwrap();
    let options = CompileOptions { triple: lowered.triple, opt_level, verify: true, ..CompileOptions::default() };
    Ok(forge::compile_module(lowered.module, &options).unwrap())
}

fn compile(triple: &str, layout: &str, body: &str, opt_level: OptLevel) -> Vec<u8> {
    try_compile(triple, layout, body, opt_level, &LowerOptions::default()).unwrap()
}

/// What the Zig front end asks for.
fn quad_math() -> LowerOptions {
    LowerOptions { quad_math: true, ..LowerOptions::default() }
}

/// The function of `op`: where a `long double` is an `fp128`, its own.
fn quad(op: &str, triple: &str) -> String {
    format!("{op}{}", if triple.starts_with("aarch64-unknown-linux") { "l" } else { "f128" })
}

#[test]
fn binary128_helpers_and_half_order() {
    let mut body = String::from("@large = global fp128 0xL1234567890ABCDEF7FFF800000000031, align 16\n");
    let mut helpers = Vec::new();
    for (op, name) in [("fadd", "addtf3"), ("fsub", "subtf3"), ("fmul", "multf3"), ("fdiv", "divtf3")] {
        body.push_str(&format!("define fp128 @{op}(fp128 %x, fp128 %y) {{\n %z = {op} fp128 %x, %y\n ret fp128 %z\n}}\n"));
        helpers.push(name);
    }
    for (pred, name) in [("oeq", "eqtf2"), ("une", "netf2"), ("olt", "lttf2"), ("ole", "letf2"), ("ogt", "gttf2"), ("oge", "getf2"), ("uno", "unordtf2")] {
        body.push_str(&format!("define i1 @{pred}(fp128 %x, fp128 %y) {{\n %z = fcmp {pred} fp128 %x, %y\n ret i1 %z\n}}\n"));
        helpers.push(name);
    }
    for (from, to, op, name) in [
        ("float", "fp128", "fpext", "extendsftf2"),
        ("double", "fp128", "fpext", "extenddftf2"),
        ("fp128", "float", "fptrunc", "trunctfsf2"),
        ("fp128", "double", "fptrunc", "trunctfdf2"),
        ("fp128", "i32", "fptosi", "fixtfsi"),
        ("fp128", "i64", "fptosi", "fixtfdi"),
        ("fp128", "i32", "fptoui", "fixunstfsi"),
        ("fp128", "i64", "fptoui", "fixunstfdi"),
        ("i32", "fp128", "sitofp", "floatsitf"),
        ("i64", "fp128", "sitofp", "floatditf"),
        ("i32", "fp128", "uitofp", "floatunsitf"),
        ("i64", "fp128", "uitofp", "floatunditf"),
    ] {
        body.push_str(&format!("define {to} @convert_{name}({from} %x) {{\n %z = {op} {from} %x to {to}\n ret {to} %z\n}}\n"));
        helpers.push(name);
    }
    for &(triple, layout) in TARGETS {
        for level in [OptLevel::O0, OptLevel::O3] {
            let bytes = compile(triple, layout, &body, level);
            let obj = object::File::parse(&*bytes).unwrap();
            let imports: Vec<_> = obj.symbols().filter(|s| s.is_undefined()).map(|s| s.name().unwrap().trim_start_matches('_')).collect();
            for name in &helpers {
                assert!(imports.contains(name), "{triple} missing {name} in {imports:?}");
            }
            assert!(bytes.windows(16).any(|s| s == 0x7fff8000000000311234567890abcdefu128.to_le_bytes()));
        }
    }
}

#[test]
fn binary128_crosses_calls_memory_and_block_edges() {
    let ir = r#"
declare fp128 @g(fp128, fp128, fp128, fp128, fp128, fp128, fp128, fp128, double, fp128)
declare fp128 @llvm.roundeven.f128(fp128)
declare fp128 @llvm.fma.f128(fp128, fp128, fp128)
define i128 @f(i128 %bits, ptr %p, i1 %cond) {
entry:
  %x = bitcast i128 %bits to fp128
  %y = load fp128, ptr %p, align 1
  %z = select i1 %cond, fp128 %x, fp128 %y
  %w = call fp128 @g(fp128 %x, fp128 %y, fp128 %z, fp128 %x, fp128 %y, fp128 %z, fp128 %x, fp128 %y, double 1.0, fp128 %z)
  br i1 %cond, label %first, label %other
first:
  %n = fneg fp128 %w
  br label %done
other:
  %q = call fp128 @llvm.roundeven.f128(fp128 %x)
  br label %done
done:
  %v = phi fp128 [ %n, %first ], [ %q, %other ]
  %r = call fp128 @llvm.fma.f128(fp128 %v, fp128 %z, fp128 0xL1234567890ABCDEF7FFF800000000031)
  store fp128 %r, ptr %p, align 1
  %b = bitcast fp128 %r to i128
  ret i128 %b
}
"#;
    for &(triple, layout) in TARGETS {
        for level in [OptLevel::O0, OptLevel::O3] {
            let bytes = try_compile(triple, layout, ir, level, &quad_math()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let imports: Vec<_> = obj.symbols().filter(|s| s.is_undefined()).map(|s| s.name().unwrap().trim_start_matches('_')).collect();
            for symbol in ["g", &quad("fma", triple), "addtf3", "subtf3"] {
                assert!(imports.contains(&symbol), "{triple} missing {symbol}");
            }
            assert!(!imports.contains(&&*quad("roundeven", triple)));
        }
    }
}

/// A C library may not have `floorf128`: the math functions are compiled only
/// for a caller that links them. The rest needs no such function.
#[test]
fn binary128_math_functions_are_opt_in() {
    let call = |ret: &str, name: String, params: &[&str]| {
        let args: Vec<_> = params.iter().zip(["%x", "%y", "%z"]).map(|(ty, v)| format!("{ty} {v}")).collect();
        let (types, args) = (params.join(", "), args.join(", "));
        format!("declare {ret} @llvm.{name}({types})\ndefine {ret} @f({args}) {{\n %r = call {ret} @llvm.{name}({args})\n ret {ret} %r\n}}\n")
    };
    let unary = |op: &str| call("fp128", format!("{op}.f128"), &["fp128"]);
    let binary = |op: &str| call("fp128", format!("{op}.f128"), &["fp128", "fp128"]);
    let ternary = |op: &str| call("fp128", format!("{op}.f128"), &["fp128", "fp128", "fp128"]);
    let scaled = |op: &str| call("fp128", format!("{op}.f128.i32"), &["fp128", "i32"]);
    let to_int = |op: &str| call("i64", format!("{op}.i64.f128"), &["fp128"]);
    let mut math = vec![("define fp128 @f(fp128 %x, fp128 %y) {\n %r = frem fp128 %x, %y\n ret fp128 %r\n}\n".to_string(), "fmod")];
    for op in ["sqrt", "floor", "ceil", "trunc", "round", "sin", "exp", "log", "fma"] {
        math.push((if op == "fma" { ternary(op) } else { unary(op) }, op));
    }
    math.push((binary("pow"), "pow"));
    math.push((scaled("ldexp"), "ldexp"));
    for op in ["lround", "llround", "lrint", "llrint"] {
        math.push((to_int(op), op));
    }
    let open = [unary("fabs"), unary("rint"), unary("nearbyint"), unary("roundeven"), binary("minnum"), binary("maxnum"), binary("copysign"), scaled("powi")];

    let imports = |bytes: &[u8]| -> Vec<String> {
        let obj = object::File::parse(bytes).unwrap();
        obj.symbols().filter(|s| s.is_undefined()).map(|s| s.name().unwrap().trim_start_matches('_').to_string()).collect()
    };
    for &(triple, layout) in TARGETS {
        for level in [OptLevel::O0, OptLevel::O3] {
            for (body, op) in &math {
                let symbol = quad(op, triple);
                match try_compile(triple, layout, body, level, &LowerOptions::default()) {
                    Err(LowerError::Unsupported(r)) => assert_eq!(r.kind, ReasonKind::FloatFormat, "{triple}: {body}"),
                    Err(e) => panic!("{triple}: {e}\n{body}"),
                    Ok(_) => panic!("{triple} compiled a call of {symbol}"),
                }
                let bytes = try_compile(triple, layout, body, level, &quad_math()).unwrap();
                assert!(imports(&bytes).contains(&symbol), "{triple} missing {symbol}");
            }
            for body in &open {
                let names = imports(&compile(triple, layout, body, level));
                assert!(names.iter().all(|s| s.ends_with("tf2") || s.ends_with("tf3")), "{triple}: {names:?}\n{body}");
            }
        }
    }
}
