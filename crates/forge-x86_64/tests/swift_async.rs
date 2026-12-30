//! Swift's asynchronous functions are not compiled for x86-64: neither one, nor
//! a call of one, may come out as an ordinary function or call.

use forge_codegen::{CodegenContext, CodegenError, Triple};
use forge_ir::parse::parse_module;

#[test]
fn asynchronous_functions_and_their_calls_are_refused() {
    let defines = "func @f(i64, i64 swiftasync) swifttailcc export {\nblock0(v0: i64, v1: i64):\n  return\n}\n";
    let calls = "decl @g(i64) swifttailcc import\nfunc @f(i64) export {\nblock0(v0: i64):\n  call @g(v0)\n  return\n}\n";
    let indirect = "func @f(i64) export {\n  sig0 = (i64 swiftasync) swifttailcc\nblock0(v0: i64):\n  call_indirect sig0, v0(v0)\n  return\n}\n";
    for ir in [defines, calls, indirect] {
        let m = parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        for triple in ["x86_64-apple-macosx14.0.0", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
            let (_, f) = m.defined_funcs().next().unwrap();
            let got = isa.compile_function(&m.decls, f, &mut CodegenContext::default());
            assert!(matches!(got, Err(CodegenError::Abi(_) | CodegenError::Unsupported(_))), "{triple}: {ir}");
        }
    }
}
