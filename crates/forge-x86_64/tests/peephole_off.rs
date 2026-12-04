//! `FORGE_X86_NO_PEEPHOLE=1` turns the emitter peepholes off: adjacent zero
//! stores stay two immediate stores, and `setcc` keeps its `movzx`. (A test
//! binary of its own: the knob is read once.)

use forge_codegen::Triple;

fn compile(ir: &str) -> Vec<u8> {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}")).code
}

#[test]
fn the_knob_keeps_immediate_zero_stores_and_movzx() {
    // SAFETY: the only test of this binary, before any code is compiled.
    unsafe { std::env::set_var("FORGE_X86_NO_PEEPHOLE", "1") };
    // mov qword [rdi + 8], 0; mov qword [rdi + 16], 0; xor eax, eax; ret
    let stores = compile("func @f(i64) -> i64 export {\nblock0(p: i64):\n z = iconst.i64 0\n store z, p+8\n store z, p+16\n return z\n}\n");
    assert_eq!(stores, [0x48, 0xc7, 0x47, 8, 0, 0, 0, 0, 0x48, 0xc7, 0x47, 16, 0, 0, 0, 0, 0x31, 0xc0, 0xc3], "{stores:02x?}");
    // cmp rdi, rsi; setb al; movzx eax, al; ret
    let setcc = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n c = icmp ult a, b\n r = uext.i64 c\n return r\n}\n");
    assert_eq!(setcc, [0x48, 0x39, 0xf7, 0x0f, 0x92, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3], "{setcc:02x?}");
}
